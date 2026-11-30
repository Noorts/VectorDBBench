import glob
import logging
import os
import pathlib
import threading
import typing
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from enum import Enum

import ir_datasets
from tqdm import tqdm
from fsspec.callbacks import Callback

from vectordb_bench import config

# Set ir_datasets to use tmp directory for both home and temp
# This ensures all downloaded files and temporary data are stored in /tmp
ir_datasets_home = pathlib.Path(config.DATASET_LOCAL_DIR) / "ir_datasets"
ir_datasets_tmp = pathlib.Path(config.DATASET_LOCAL_DIR) / "ir_datasets_tmp"
os.environ.setdefault("IR_DATASETS_HOME", str(ir_datasets_home))
os.environ.setdefault("IR_DATASETS_TMP", str(ir_datasets_tmp))


logging.getLogger("s3fs").setLevel(logging.CRITICAL)

log = logging.getLogger(__name__)

DatasetReader = typing.TypeVar("DatasetReader")


class DatasetSource(Enum):
    S3 = "S3"
    AliyunOSS = "AliyunOSS"
    IR_DATASETS = "IR_DATASETS"
    HuggingFace = "HuggingFace"

    def reader(self, alternative_s3_bucket: bool = False) -> DatasetReader:
        if alternative_s3_bucket:
            assert (
                config.ALTERNATIVE_AWS_S3_URL
            ), "The ALTERNATIVE_AWS_S3_URL environment variable is not set. The dataset you're using is stored in a private AWS S3 bucket. Please specify the bucket details. See the README."
            assert (
                config.ALTERNATIVE_AWS_S3_REGION
            ), "The ALTERNATIVE_AWS_S3_REGION environment variable is not set. The dataset you're using is stored in a private AWS S3 bucket. Please specify the bucket details. See the README."

            return AwsS3Reader(remote_root=config.ALTERNATIVE_AWS_S3_URL, region_name=config.ALTERNATIVE_AWS_S3_REGION)

        if self == DatasetSource.S3:
            return AwsS3Reader()

        if self == DatasetSource.AliyunOSS:
            return AliyunOSSReader()

        if self == DatasetSource.IR_DATASETS:
            return IRDatasetsReader()

        if self == DatasetSource.HuggingFace:
            return HuggingFaceReader()

        return None


class DatasetReader(ABC):
    source: DatasetSource
    remote_root: str

    @abstractmethod
    def read(
        self,
        dataset: str,
        files: list[str],
        local_ds_root: pathlib.Path,
        *,
        revision: str | None = None,
    ) -> dict[str, pathlib.Path]:
        """read dataset files from remote_root to local_ds_root,

        Args:
            dataset(str): for instance "sift_small_500k"
            files(list[str]):  all filenames of the dataset
            local_ds_root(pathlib.Path): whether to write the remote data.
        """

    @abstractmethod
    def validate_file(self, remote: pathlib.Path, local: pathlib.Path) -> bool:
        pass


# TODO: Separate S3 tracking (relies on base class) from AliyunOSS tracking (relies on special callback method).
# TODO: Reduce code duplication?
class ProgressUpdateCallback(Callback):
    """Tracks download progress of a single file at byte granularity. Multiple instances (one per file, possibly
    downloading concurrently) can share one tqdm progress bar."""

    _lock = threading.Lock()

    def __init__(self, tqdm_progress_bar):
        super().__init__()
        self.tqdm_progress_bar = tqdm_progress_bar
        self.file_bytes = 0

    def _advance(self, inc):
        if inc:
            with self._lock:
                self.tqdm_progress_bar.update(inc)

    def relative_update(self, inc=1):
        """For fsspec: called with incremental byte count."""
        self.file_bytes += inc
        self._advance(inc)

    def absolute_update(self, bytes_consumed):
        """For oss2: called with absolute byte count for current file."""
        inc = bytes_consumed - self.file_bytes
        self.file_bytes = bytes_consumed
        self._advance(inc)

    def finish_file(self, file_size):
        """Make sure the bar accounts for exactly `file_size` bytes for this file once it is done."""
        self.absolute_update(file_size)

    def as_oss2_callback(self):
        """Returns a callback function compatible with oss2's progress_callback signature."""

        def oss2_progress(bytes_consumed, total_bytes):
            self.absolute_update(bytes_consumed)

        return oss2_progress


class AliyunOSSReader(DatasetReader):
    source: DatasetSource = DatasetSource.AliyunOSS
    remote_root: str = config.ALIYUN_OSS_URL

    def __init__(self):
        import oss2

        self.bucket = oss2.Bucket(oss2.AnonymousAuth(), self.remote_root, "benchmark", True)

    def validate_file(self, remote: pathlib.Path, local: pathlib.Path) -> bool:
        info = self.bucket.get_object_meta(remote.as_posix())

        # check size equal
        remote_size, local_size = info.content_length, local.stat().st_size
        if remote_size != local_size:
            log.info(f"local file: {local} size[{local_size}] not match with remote size[{remote_size}]")
            return False

        return True

    def read(
        self,
        dataset: str,
        files: list[str],
        local_ds_root: pathlib.Path,
        *,
        revision: str | None = None,
    ) -> dict[str, pathlib.Path]:
        downloads = []
        if not local_ds_root.exists():
            log.info(f"local dataset root path not exist, creating it: {local_ds_root}")
            local_ds_root.mkdir(parents=True)
            downloads = [
                (
                    pathlib.PurePosixPath("benchmark", dataset, f),
                    local_ds_root.joinpath(f),
                )
                for f in files
            ]

        else:
            for file in files:
                remote_file = pathlib.PurePosixPath("benchmark", dataset, file)
                local_file = local_ds_root.joinpath(file)

                if (not local_file.exists()) or (not self.validate_file(remote_file, local_file)):
                    log.info(f"local file: {local_file} not match with remote: {remote_file}; add to downloading list")
                    downloads.append((remote_file, local_file))

        if len(downloads) == 0:
            return {file: local_ds_root / file for file in files}

        total_bytes_to_download = sum(
            self.bucket.get_object_meta(remote.as_posix()).content_length for remote, _ in downloads
        )
        log.info(
            f"Started downloading files from AliyunOSS, total count: {len(downloads)}, total size: {total_bytes_to_download / (1024**3):.2f} GB"
        )

        total_files = len(downloads)
        tqdm_progress_bar = tqdm(
            total=total_bytes_to_download,
            desc=f"Downloaded (0/{total_files} files)",
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
        )
        files_completed = 0

        for remote_file, local_file in downloads:
            log.debug(f"Downloading file '{remote_file}' to '{local_file}'")
            file_size = self.bucket.get_object_meta(remote_file.as_posix()).content_length

            callback = ProgressUpdateCallback(tqdm_progress_bar)
            self.bucket.get_object_to_file(
                remote_file.as_posix(),
                local_file.absolute(),
                progress_callback=callback.as_oss2_callback(),
            )
            callback.finish_file(file_size)
            files_completed += 1
            tqdm_progress_bar.set_description(f"Downloaded ({files_completed}/{total_files} files)")

        tqdm_progress_bar.close()
        log.info(f"Completed downloading all files, downloaded file count = {len(downloads)}")
        return {file: local_ds_root / file for file in files}


class AwsS3Reader(DatasetReader):
    source: DatasetSource = DatasetSource.S3
    remote_root: str
    region_name: str

    def __init__(self, remote_root: str = config.AWS_S3_URL, region_name: str = "us-west-2"):
        import s3fs

        self.remote_root = remote_root
        self.region_name = region_name

        self.fs = s3fs.S3FileSystem(
            anon=True,
            client_kwargs={"region_name": region_name},
        )

    def ls_all(self, dataset: str):
        dataset_root_dir = pathlib.Path(self.remote_root, dataset)
        log.info(f"listing dataset: {dataset_root_dir}")
        names = self.fs.ls(dataset_root_dir)
        for n in names:
            log.info(n)
        return names

    def read(
        self,
        dataset: str,
        files: list[str],
        local_ds_root: pathlib.Path,
        *,
        revision: str | None = None,
    ) -> dict[str, pathlib.Path]:
        downloads = []
        if not local_ds_root.exists():
            log.info(f"local dataset root path not exist, creating it: {local_ds_root}")
            local_ds_root.mkdir(parents=True)
            downloads = [pathlib.PurePosixPath(self.remote_root, dataset, f) for f in files]

        else:
            for file in files:
                remote_file = pathlib.PurePosixPath(self.remote_root, dataset, file)
                local_file = local_ds_root.joinpath(file)

                if (not local_file.exists()) or (not self.validate_file(remote_file, local_file)):
                    log.info(f"local file: {local_file} not match with remote: {remote_file}; add to downloading list")
                    downloads.append(remote_file)

        if len(downloads) == 0:
            return {file: local_ds_root / file for file in files}

        total_bytes_to_download = sum(self.fs.info(f).get("size", 0) for f in downloads)
        log.info(
            f"Started downloading files from S3 in parallel, total count: {len(downloads)}, total size: {total_bytes_to_download / (1024**3):.2f} GB"
        )

        total_files = len(downloads)
        tqdm_progress_bar = tqdm(
            total=total_bytes_to_download,
            desc=f"Downloaded (0/{total_files} files)",
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
        )

        def _download(s3_file: pathlib.PurePosixPath):
            log.debug(f"Downloading file '{s3_file}' to '{local_ds_root}'")
            file_size = self.fs.info(s3_file).get("size", 0)
            callback = ProgressUpdateCallback(tqdm_progress_bar)
            local_file = local_ds_root / s3_file.name
            self.fs.get_file(s3_file.as_posix(), local_file.as_posix(), callback=callback)
            callback.finish_file(file_size)

        files_completed = 0
        with ThreadPoolExecutor(max_workers=12) as pool:
            futures = [pool.submit(_download, s3_file) for s3_file in downloads]
            for future in as_completed(futures):
                future.result()
                files_completed += 1
                tqdm_progress_bar.set_description(f"Downloaded ({files_completed}/{total_files} files)")

        tqdm_progress_bar.close()
        log.info(f"Completed downloading all files, downloaded file count = {len(downloads)}")
        return {file: local_ds_root / file for file in files}

    def validate_file(self, remote: pathlib.Path, local: pathlib.Path) -> bool:
        # info() uses ls() inside, maybe we only need to ls once
        info = self.fs.info(remote)

        # check size equal
        remote_size, local_size = info.get("size"), local.stat().st_size
        if remote_size != local_size:
            log.info(f"local file: {local} size[{local_size}] not match with remote size[{remote_size}]")
            return False

        return True


class IRDatasetsReader(DatasetReader):
    """Reader for ir_datasets based datasets"""

    source: DatasetSource = DatasetSource.IR_DATASETS
    remote_root: str = ""  # Not used for ir_datasets

    def __init__(self):
        self.ir_datasets = ir_datasets

    def read(
        self,
        dataset: str,
        files: list[str],
        local_ds_root: pathlib.Path,
        *,
        revision: str | None = None,
    ) -> dict[str, pathlib.Path]:
        """
        Download FTS dataset using ir_datasets API

        Args:
            dataset: ir_datasets dataset name
            files: Expected output files (ignored, not used)
            local_ds_root: Local directory (not used, ir_datasets handles its own cache)
        """
        log.info(f"Downloading FTS dataset '{dataset}' using ir_datasets")

        try:
            # Load dataset using ir_datasets - this will download if needed
            # ir_datasets handles caching automatically
            # Actual data download happens lazily when iterating
            self.ir_datasets.load(dataset)
            log.info(f"Successfully loaded dataset: {dataset}")

        except Exception:
            log.exception(f"Failed to download FTS dataset '{dataset}'")
            raise
        return {}

    def validate_file(self, remote: pathlib.Path, local: pathlib.Path) -> bool:
        """For ir_datasets, we don't validate against remote files"""
        # ir_datasets handles its own caching and validation
        return local.exists() and local.stat().st_size > 0


class HuggingFaceReader(DatasetReader):
    """Resolve selected files from a Hugging Face dataset repository."""

    source: DatasetSource = DatasetSource.HuggingFace
    remote_root: str = "https://huggingface.co/datasets"

    def read(
        self,
        dataset: str,
        files: list[str],
        local_ds_root: pathlib.Path,
        *,
        revision: str | None = None,
    ) -> dict[str, pathlib.Path]:
        from huggingface_hub import hf_hub_download, snapshot_download

        if any(glob.has_magic(file) for file in files):
            try:
                snapshot_root = pathlib.Path(
                    snapshot_download(
                        repo_id=dataset,
                        repo_type="dataset",
                        revision=revision,
                        cache_dir=local_ds_root,
                        allow_patterns=files,
                    )
                )
            except Exception as exc:
                msg = f"Failed to download {dataset} at revision {revision or 'default'}"
                raise RuntimeError(msg) from exc

            resolved = {}
            for selector in files:
                matches = sorted(path for path in snapshot_root.glob(selector) if path.is_file())
                if not matches:
                    msg = f"No files in {dataset} match selector {selector!r} at revision {revision or 'default'}"
                    raise RuntimeError(msg)
                for path in matches:
                    name = path.relative_to(snapshot_root).as_posix()
                    resolved.setdefault(name, path)
            return resolved

        local_ds_root.mkdir(parents=True, exist_ok=True)
        resolved = {}
        for file in files:
            try:
                resolved[file] = pathlib.Path(
                    hf_hub_download(
                        repo_id=dataset,
                        filename=file,
                        repo_type="dataset",
                        revision=revision,
                        cache_dir=local_ds_root,
                    )
                )
            except Exception as exc:
                msg = f"Failed to download {dataset}/{file} at revision {revision or 'default'}"
                raise RuntimeError(msg) from exc
        return resolved

    def validate_file(self, remote: pathlib.Path, local: pathlib.Path) -> bool:
        return local.exists() and local.stat().st_size > 0
