"""Main OCTRON analysis/training class.

Wraps ultralytics models (YOLO and RT-DETR) as the training/inference
backend for OCTRON.
See also: https://docs.ultralytics.com/models/yolo11
"""

import gc
import importlib.util
import json
import os
import queue  # For training progress updates
import random
import shutil
import signal
import struct
import subprocess  # Used to launch the training logger UI (MLflow)
import sys
import threading  # For training to run in a separate thread
import time
import webbrowser  # Used to launch the training logger UI (MLflow)
from datetime import datetime
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _get_version
from pathlib import Path

import napari
import numpy as np
import yaml
from boxmot import create_tracker
from natsort import natsorted
from skimage import measure
from tqdm import tqdm

try:
    octron_version = _get_version("octron")
except PackageNotFoundError:
    # Running from source without an installed distribution.
    octron_version = "no version"
octron_base_path = Path(__file__).parent.parent.resolve()
import contextlib

from loguru import logger

from octron.analysis_octron.helpers.analysis_checks import (
    check_analysis_models,
)
from octron.analysis_octron.helpers.analysis_zarr import (
    create_prediction_store,
    create_prediction_zarr,
)
from octron.analysis_octron.helpers.polygons import (
    find_objects_in_mask,
    get_polygons,
    postprocess_mask,
    watershed_mask,
)
from octron.analysis_octron.helpers.training import (
    collect_labels,
    pick_random_frames,
    prune_frames_by_geometry,
    train_test_val,
)
from octron.sam_octron.helpers.sam_zarr import mark_frames_annotated
from octron.tracking.helpers.tracker_checks import (
    load_boxmot_tracker_config,
    load_boxmot_trackers,
    resolve_tracker,
)

from .helpers.analysis_results import AnalysisResults

MIN_SIZE_RATIO_OBJECT_FRAME = (
    0.00001  # Minimum size ratio of an object to the whole image
)
# 0.00001: for a 1024x1024 image, this is ~ 11 pixels
MIN_SIZE_RATIO_OBJECT_MAX = (
    0.01  # Minimum size ratio of an object to the largest object in the frame
)


class AnalysisOctron:
    """Ultralytics-based (YOLO / RT-DETR) model class for OCTRON data.

    This class encapsulates the full pipeline for preparing annotation
    data from OCTRON, generating training datasets, and training
    segmentation or detection models. It also contains
    visualization methods for (custom / trained) models.

    """

    def __init__(
        self, models_yaml_path=None, project_path=None, clean_training_dir=True
    ):
        """Initialize AnalysisOctron with project and model paths.

        Parameters
        ----------
        models_yaml_path : str or Path
            Path to list of available (standard, pre-trained) models.
        project_path : str or Path, optional
            Path to the OCTRON project directory.
        clean_training_dir : bool
            Whether to clean the training directory if it is not empty.
            Default is True.

        """
        self.clean_training_dir = clean_training_dir
        try:
            from ultralytics import settings

            self.analysis_settings = settings
        except ImportError as e:
            raise ImportError(
                "ultralytics is required to run this class."
            ) from e

        # Set up internal variables
        self._project_path = None  # Use private variable for property
        self.training_path = None
        self.data_path = None
        self.model = None
        self.label_dict = None
        self._config_path = None  # Use private variable for property
        self.models_dict = {}
        self.enable_watershed = False
        self.prune_empty_labels = True  # Updated by prepare_labels()
        # Set by handler before directory setup ('segment' or 'detect')
        self.train_mode = None

        if models_yaml_path is not None:
            self.models_yaml_path = Path(models_yaml_path)
            if not self.models_yaml_path.exists():
                raise FileNotFoundError(
                    f"Model YAML file not found: {self.models_yaml_path}"
                )

            # Check base models, download if needed
            self.models_dict = check_analysis_models(
                YOLO_BASE_URL=None,
                models_yaml_path=self.models_yaml_path,
                force_download=False,
            )
        else:
            logger.warning(
                "No models YAML path provided. Model dictionary will be empty."
            )

        # If a project path was provided, set it through the property setter
        if project_path is not None:
            self.project_path = project_path  # Uses the property setter

            # Setup training directories after project_path is validated
            self._setup_training_directories(self.clean_training_dir)

    def __repr__(self):
        """Return a string representation of the AnalysisOctron object."""
        pr = f"AnalysisOctron(project_path={self.project_path})"
        models = [
            f"{k}: seg={v['model_path_seg']}, detect={v['model_path_detect']}"
            for k, v in self.models_dict.items()
        ]
        return pr + f"\nModels: {models}"

    @property
    def project_path(self):
        """Return the project path."""
        return self._project_path

    @project_path.setter
    def project_path(self, path):
        """Set the project path with validation.

        Parameters
        ----------
        path : str or Path
            Path to the OCTRON project directory

        Raises
        ------
        FileNotFoundError
            If the path doesn't exist
        TypeError
            If the path is not a string or Path object

        """
        if path is None:
            self._project_path = None
            return

        if isinstance(path, str):
            path = Path(path)
        elif not isinstance(path, Path):
            raise TypeError(
                "project_path must be a string or Path object, "
                f"got {type(path)}"
            )
        # Sanity checks
        if not path.exists():
            raise FileNotFoundError(f"Project path not found: {path}")
        if not path.is_dir():
            raise NotADirectoryError(
                f"Project path must be a directory: {path}"
            )

        # Path is valid, set it
        self._project_path = path
        logger.info(f"Project path set to: {self._project_path.as_posix()}")

        # Update dependent paths if they were previously set
        if self._project_path is not None:
            self.training_path = self._project_path / "model"
            self.data_path = self.training_path / "training_data"
            # Setup training directories after project_path is validated
            self._setup_training_directories(self.clean_training_dir)

    @property
    def config_path(self):
        """Path to the training config (``ultralytics_config.yaml``).

        Derived from ``data_path`` when not explicitly set, so callers (CLI,
        GUI, programmatic) do not need to assign it manually after a split:
        as long as ``project_path`` is set it resolves to
        ``<project>/model/training_data/ultralytics_config.yaml``.
        ``write_analysis_config`` still assigns it explicitly. Returns
        ``None`` only when ``data_path`` is also unset.
        """
        if self._config_path is not None:
            return self._config_path
        if self.data_path is not None:
            return self.data_path / "ultralytics_config.yaml"
        return None

    @config_path.setter
    def config_path(self, value):
        self._config_path = Path(value) if value is not None else None

    def _setup_training_directories(self, clean_training_dir):
        """Set up folders for training.

        This is called from the constructor and when the project path
        is set.

        When clean_training_dir is True, only the training data
        directory is removed. The model checkpoint directory
        ('training/') is only removed when there is a mismatch
        between the existing train mode and the current train mode.

        Parameters
        ----------
        clean_training_dir : bool
            Whether to clean the training data directory if it's not empty

        """
        if self._project_path is None:
            raise ValueError(
                "Project path must be set before setting up "
                "training directories"
            )

        # Setup folders for training
        self.training_path = (
            self._project_path / "model"
        )  # Path to all training and model output
        self.data_path = (
            self.training_path / "training_data"
        )  # Path to training data

        # Folder checks
        try:
            self.training_path.mkdir(exist_ok=False)
        except FileExistsError:
            if clean_training_dir:
                # Check for train mode mismatch before cleaning
                # Only remove the model checkpoint directory if the
                # mode has changed
                if self.train_mode is not None:
                    existing_config_path = (
                        self.data_path / "ultralytics_config.yaml"
                    )
                    if existing_config_path.exists():
                        with open(existing_config_path) as f:
                            existing_config = yaml.safe_load(f)
                        existing_mode = existing_config.get(
                            "train_mode", "segment"
                        )
                        if existing_mode != self.train_mode:
                            model_subdir = self.training_path / "training"
                            if model_subdir.exists():
                                shutil.rmtree(model_subdir)
                                logger.warning(
                                    f"Train mode mismatch "
                                    f"({existing_mode} → {self.train_mode}): "
                                    f"removed model checkpoint directory "
                                    f"'{model_subdir.as_posix()}'"
                                )
                # Only remove training data, preserving model
                # checkpoints
                if self.data_path.exists():
                    shutil.rmtree(self.data_path)
                    logger.info(
                        "Cleaned training data directory "
                        f'"{self.data_path.as_posix()}"'
                    )

    ##### TRAINING DATA PREPARATION ###################################
    def prepare_labels(
        self,
        prune_empty_labels=True,
        min_num_frames=5,
        verbose=False,
    ):
        """Find and parse all object organizer .json files from OCTRON.

        Uses collect_labels() to find all object organizer .json files
        from OCTRON and parse them to extract labels. Check
        collect_labels() function for input arguments.
        """
        self.prune_empty_labels = prune_empty_labels
        self.label_dict = collect_labels(
            self.project_path,
            prune_empty_labels=prune_empty_labels,
            min_num_frames=min_num_frames,
            verbose=verbose,
        )
        logger.debug(f"Found {len(self.label_dict)} organizer files")

    def prepare_polygons(self):
        """Calculate polygons for each mask in each label of label_dict.

        Optional watershedding is performed on the masks, and the
        polygons are extracted from the resulting labels. Whether
        watershedding is performed is determined by the
        enable_watershed attribute in this class.

        I am doing some kind of "optimal" watershedding here, by
        determining the median object diameter from a random subset
        of masks. This is then used to determine the min peak
        distance for the watershedding.

        Parameters
        ----------
        label_dict : dict : output from collect_labels()
            Dictionary containing project subfolders,
            and their corresponding labels, annotated frames, masks
            and video data.
            keys: project_subfolder
            values: dict
                keys: label_id, video
                values: dict, video
                    dict:
                        keys: label, frames, masks, color
                        values: label (str), # Name of the label
                                corresponding to current ID
                                frames (np.array), # Annotated frame
                                indices for the label
                                masks (list of zarr arrays), # Mask
                                zarr arrays
                                color (list) # Color of the label
                                (RGBA, [0,1])
                    video: FastVideoReader object

        Creates
        -------
        label_dict : dict : Dictionary containing project subfolders,
                            and their corresponding labels, annotated
                            frames, masks, polygons and video data.
            keys: project_subfolder
            values: dict
                keys: label_id, video
                values: dict, video
                    dict:
                        keys: label, frames, masks, polygons, color
                        values: label (str), # Name of the label
                                corresponding to current ID
                                frames (np.array), # Annotated frame
                                indices for the label
                                masks (list of zarr arrays), # Mask
                                zarr arrays
                                polygons (dict) # Polygons for each
                                frame index
                                color (list) # Color of the label
                                (RGBA, [0,1])
                    video: FastVideoReader object

        Yields
        ------
        no_entry : int
            Number of entry processed
        total_label_dict : int
            Total number of entries in label_dict (all json files)
        label : str
            Current label name
        frame_no : int
            Current frame number being processed
        total_frames : int
            Total number of frames for the current label


        """
        if self.label_dict is None:
            raise ValueError(
                "No labels found. Please run prepare_labels() first."
            )

        logger.debug(f"Watershed: {self.enable_watershed}")
        for no_entry, labels in enumerate(self.label_dict.values(), start=1):
            min_area = None

            for entry in labels:
                if entry == "video" or entry == "video_file_path":
                    continue
                label = labels[entry]["label"]
                frames = labels[entry]["frames"]
                mask_arrays = labels[entry]["masks"]  # zarr array

                if self.enable_watershed:
                    # On a subset of masks, determine object properties
                    random_frames = pick_random_frames(frames, n=25)
                    obj_diameters = []
                    for f in random_frames:
                        for mask_array in mask_arrays:
                            sample_mask = mask_array[f]
                            if sample_mask.sum() == 0:
                                continue
                            else:
                                if min_area is None:
                                    # Determine area threshold once
                                    min_area = (
                                        MIN_SIZE_RATIO_OBJECT_FRAME
                                        * sample_mask.shape[0]
                                        * sample_mask.shape[1]
                                    )
                                sample_labeled = measure.label(
                                    sample_mask > 0,
                                    background=0,
                                    connectivity=2,
                                )
                                regions = measure.regionprops(sample_labeled)
                                for r_ in regions:
                                    if r_.area < min_area:
                                        continue
                                    # Choosing feret diameter as a
                                    # measure of object size
                                    # See https://en.wikipedia.org/wiki/Feret_diameter  # noqa: E501
                                    # and https://scikit-image.org/docs/stable/api/skimage.measure.html  # noqa: E501
                                    # "Maximum Feret's diameter
                                    # computed as the longest distance
                                    # between points around a region's
                                    # convex hull contour
                                    # as determined by find_contours."
                                    obj_diameters.append(r_.feret_diameter_max)

                    # Now we can make assumptions about the median
                    # diameter of the objects
                    # I use this for "optimal" watershed parameters
                    median_obj_diameter = np.nanmedian(obj_diameters)
                    if np.isnan(median_obj_diameter):
                        # Pretty arbitrary, but should work for most cases
                        median_obj_diameter = 5
                    if median_obj_diameter < 1:
                        median_obj_diameter = 5

                ##################################################################################
                polys = {}  # Collected polygons over frame indices
                for f_no, f in tqdm(
                    enumerate(frames, start=1),
                    desc=f"Polygons for label {label}",
                    total=len(frames),
                    unit="frames",
                    leave=True,
                ):
                    mask_polys = []  # List of polygons for the current frame
                    for mask_array in mask_arrays:
                        mask_raw = mask_array[f]
                        # Determine area threshold
                        min_area = (
                            MIN_SIZE_RATIO_OBJECT_FRAME
                            * mask_raw.shape[0]
                            * mask_raw.shape[1]
                        )
                        # Split ID-encoded multi-object masks into
                        # per-ID binary sub-masks.
                        # ID-encoded masks have values > 1 (each
                        # unique positive int = one object).
                        # Legacy binary masks (0/1) pass through unchanged.
                        positive_ids = np.unique(mask_raw)
                        positive_ids = positive_ids[positive_ids > 0]
                        if len(positive_ids) > 1 or np.any(positive_ids > 1):
                            sub_masks = [
                                (mask_raw == oid).astype(np.uint8)
                                for oid in positive_ids
                            ]
                        else:
                            sub_masks = [
                                np.clip(mask_raw, 0, 1).astype(np.uint8)
                            ]
                        for mask_current_array in sub_masks:
                            if self.enable_watershed:
                                # Watershed
                                try:
                                    _, water_masks = watershed_mask(
                                        mask_current_array,
                                        footprint_diameter=median_obj_diameter,
                                        min_size_ratio=MIN_SIZE_RATIO_OBJECT_MAX,
                                        plot=False,
                                    )
                                except AssertionError:
                                    # The mask is empty at this frame
                                    # or the object spans the whole
                                    # frame
                                    continue
                                # Loop over watershedded masks
                                for mask in water_masks:
                                    # AssertionError: the mask is empty at
                                    # this frame. This happens if there is
                                    # more than one mask zarr array (because
                                    # there are multiple instances of a
                                    # label), and the current label is not
                                    # present in the current mask array.
                                    with contextlib.suppress(AssertionError):
                                        mask_polys.append(get_polygons(mask))
                            else:
                                # No watershedding
                                mask_labeled = np.asarray(
                                    measure.label(mask_current_array)
                                )
                                unique_labels = np.unique(mask_labeled)
                                assert len(unique_labels) >= 1, (
                                    f"Labeling failed for {label} "
                                    f"in frame {f_no}"
                                )
                                # Get new region props to filter out
                                # small-ish regions
                                props = measure.regionprops_table(
                                    mask_labeled, properties=("area", "label")
                                )
                                if not len(props["area"]):
                                    continue
                                # Filter out small objects by setting
                                # them to 0 and those that are smaller
                                # than a certain size ratio smaller
                                # than the max object size
                                max_area = np.percentile(props["area"], 99.0)
                                for i, area in enumerate(props["area"]):
                                    if area < min_area:
                                        mask_labeled[
                                            mask_labeled == props["label"][i]
                                        ] = 0
                                    if (
                                        area
                                        < MIN_SIZE_RATIO_OBJECT_MAX * max_area
                                    ):
                                        mask_labeled[
                                            mask_labeled == props["label"][i]
                                        ] = 0
                                if np.sum(mask_labeled) == 0:
                                    # No objects found after filtering
                                    continue
                                unique_labels = np.unique(mask_labeled)
                                for lbl in unique_labels:
                                    if lbl == 0:
                                        # Background
                                        continue
                                    else:
                                        # Re-initialize the mask
                                        mask_current_array = np.zeros_like(
                                            mask_current_array
                                        )
                                        mask_current_array[
                                            mask_labeled == lbl
                                        ] = 1
                                        mask_polys.append(
                                            get_polygons(mask_current_array)
                                        )

                    polys[f] = mask_polys
                    # Yield, to update the progress bar
                    yield (
                        (
                            no_entry,
                            len(self.label_dict),
                            label,
                            f_no,
                            len(frames),
                        )
                    )

                labels[entry]["polygons"] = polys

            # Drop frames whose polygons came out empty (cross-label
            # intersection when pruning, else per label). Shared with
            # prepare_bboxes via prune_frames_by_geometry.
            prune_frames_by_geometry(
                labels, self.prune_empty_labels, "polygons"
            )

    def prepare_bboxes(self):
        """Calculate bounding boxes for each mask in each label of label_dict.

        Optional watershedding is performed on the masks to separate
        touching instances (same logic as prepare_polygons). The
        bounding box for each object is extracted as normalized
        (x_center, y_center, width, height).

        Creates
        -------
        labels[entry]['bboxes'] : dict
            Dictionary mapping frame_id -> list of (x_center,
            y_center, width, height) tuples, all normalized to [0, 1]
            relative to mask dimensions.

        Yields
        ------
        no_entry : int
            Number of entry processed
        total_label_dict : int
            Total number of entries in label_dict (all json files)
        label : str
            Current label name
        frame_no : int
            Current frame number being processed
        total_frames : int
            Total number of frames for the current label

        """
        if self.label_dict is None:
            raise ValueError(
                "No labels found. Please run prepare_labels() first."
            )

        logger.debug(f"Watershed: {self.enable_watershed}")
        for no_entry, labels in enumerate(self.label_dict.values(), start=1):
            min_area = None

            for entry in labels:
                if entry == "video" or entry == "video_file_path":
                    continue
                label = labels[entry]["label"]
                frames = labels[entry]["frames"]
                mask_arrays = labels[entry]["masks"]  # zarr arrays

                if self.enable_watershed:
                    # On a subset of masks, determine object properties
                    random_frames = pick_random_frames(frames, n=25)
                    obj_diameters = []
                    for f in random_frames:
                        for mask_array in mask_arrays:
                            sample_mask = mask_array[f]
                            if sample_mask.sum() == 0:
                                continue
                            else:
                                if min_area is None:
                                    min_area = (
                                        MIN_SIZE_RATIO_OBJECT_FRAME
                                        * sample_mask.shape[0]
                                        * sample_mask.shape[1]
                                    )
                                sample_labeled = measure.label(
                                    sample_mask > 0,
                                    background=0,
                                    connectivity=2,
                                )
                                regions = measure.regionprops(sample_labeled)
                                for r_ in regions:
                                    if r_.area < min_area:
                                        continue
                                    obj_diameters.append(r_.feret_diameter_max)

                    median_obj_diameter = np.nanmedian(obj_diameters)
                    if np.isnan(median_obj_diameter):
                        median_obj_diameter = 5
                    if median_obj_diameter < 1:
                        median_obj_diameter = 5

                ##################################################################################
                bboxes_dict = {}  # frame_id -> list of bbox tuples
                for f_no, f in tqdm(
                    enumerate(frames, start=1),
                    desc=f"Bboxes for label {label}",
                    total=len(frames),
                    unit="frames",
                    leave=True,
                ):
                    frame_bboxes = []
                    for mask_array in mask_arrays:
                        mask_raw = mask_array[f]
                        h, w = mask_raw.shape
                        min_area = MIN_SIZE_RATIO_OBJECT_FRAME * h * w
                        # Split ID-encoded multi-object masks into
                        # per-ID binary sub-masks.
                        positive_ids = np.unique(mask_raw)
                        positive_ids = positive_ids[positive_ids > 0]
                        if len(positive_ids) > 1 or np.any(positive_ids > 1):
                            sub_masks = [
                                (mask_raw == oid).astype(np.uint8)
                                for oid in positive_ids
                            ]
                        else:
                            sub_masks = [
                                np.clip(mask_raw, 0, 1).astype(np.uint8)
                            ]
                        for mask_current in sub_masks:
                            if self.enable_watershed:
                                try:
                                    _, water_masks = watershed_mask(
                                        mask_current,
                                        footprint_diameter=median_obj_diameter,
                                        min_size_ratio=MIN_SIZE_RATIO_OBJECT_MAX,
                                        plot=False,
                                    )
                                except AssertionError:
                                    continue
                                for mask in water_masks:
                                    mask_labeled = np.asarray(
                                        measure.label(mask)
                                    )
                                    props = measure.regionprops(mask_labeled)
                                    for region in props:
                                        if region.area < min_area:
                                            continue
                                        min_row, min_col, max_row, max_col = (
                                            region.bbox
                                        )
                                        bbox_w = (max_col - min_col) / w
                                        bbox_h = (max_row - min_row) / h
                                        x_center = (
                                            (min_col + max_col) / 2.0 / w
                                        )
                                        y_center = (
                                            (min_row + max_row) / 2.0 / h
                                        )
                                        frame_bboxes.append(
                                            (
                                                x_center,
                                                y_center,
                                                bbox_w,
                                                bbox_h,
                                            )
                                        )
                            else:
                                mask_labeled = np.asarray(
                                    measure.label(mask_current)
                                )
                                props = measure.regionprops(mask_labeled)
                                if not props:
                                    continue

                                areas = [r.area for r in props]
                                max_area = np.percentile(areas, 99.0)

                                for region in props:
                                    if region.area < min_area:
                                        continue
                                    if (
                                        region.area
                                        < MIN_SIZE_RATIO_OBJECT_MAX * max_area
                                    ):
                                        continue
                                    min_row, min_col, max_row, max_col = (
                                        region.bbox
                                    )
                                    bbox_w = (max_col - min_col) / w
                                    bbox_h = (max_row - min_row) / h
                                    x_center = (min_col + max_col) / 2.0 / w
                                    y_center = (min_row + max_row) / 2.0 / h
                                    frame_bboxes.append(
                                        (x_center, y_center, bbox_w, bbox_h)
                                    )

                    bboxes_dict[f] = frame_bboxes
                    yield (
                        no_entry,
                        len(self.label_dict),
                        label,
                        f_no,
                        len(frames),
                    )

                labels[entry]["bboxes"] = bboxes_dict

            # Drop frames whose bboxes came out empty (shared with
            # prepare_polygons via prune_frames_by_geometry).
            prune_frames_by_geometry(labels, self.prune_empty_labels, "bboxes")

    def prepare_geometry(self):
        """Generate training geometry, dispatching on ``self.train_mode``.

        Runs :meth:`prepare_bboxes` for ``'detect'`` and
        :meth:`prepare_polygons` otherwise (``'segment'``), so CLI and
        GUI select geometry once, here, instead of duplicating the
        mode branch. Yields the same progress tuples
        ``(no_entry, total, label, frame_no, total_frames)`` as the
        underlying method.
        """
        if self.train_mode == "detect":
            yield from self.prepare_bboxes()
        else:
            yield from self.prepare_polygons()

    @staticmethod
    def _validate_split_fractions(training_fraction, validation_fraction):
        """Validate train/val split fractions (shared guard for callers).

        The test split is the remainder, so the two fractions must
        leave room for it. Raises ``ValueError`` on invalid input.
        """
        if not 0.0 < training_fraction < 1.0:
            raise ValueError(
                f"training_fraction must be in (0, 1); "
                f"got {training_fraction!r}"
            )
        if not 0.0 <= validation_fraction < 1.0:
            raise ValueError(
                f"validation_fraction must be in [0, 1); "
                f"got {validation_fraction!r}"
            )
        if training_fraction + validation_fraction >= 1.0:
            raise ValueError(
                f"training_fraction + validation_fraction must be < 1 "
                f"(test split = remainder); got {training_fraction} + "
                f"{validation_fraction} = "
                f"{training_fraction + validation_fraction}"
            )

    def prepare_split(
        self,
        training_fraction=0.7,
        validation_fraction=0.15,
        random_seed=88,
        buffer=1,
        verbose=False,
    ):
        """Split frames into train/val/test, consistently across labels.

        The split is decided once per frame over the union of all labels'
        frames in each subfolder (via train_test_val), then each label's
        frames_split is derived by filtering that one assignment to the
        label's own frames. This keeps a frame in the SAME split for every
        label (no cross-label leakage) regardless of pruning; pruning only
        controls which frames are in the pool. random_seed makes the split
        reproducible. buffer sets how many frames are dropped at each
        train/val/test block boundary (forwarded to train_test_val).
        """
        self._validate_split_fractions(training_fraction, validation_fraction)
        if self.label_dict is None:
            raise ValueError(
                "No labels found. Please run prepare_labels() first."
            )

        for labels in self.label_dict.values():
            entries = [
                e for e in labels if e not in ("video", "video_file_path")
            ]
            if not entries:
                continue
            # One split decision per frame over the union of every label's
            # frames, so a frame shared by multiple labels always lands in
            # the same split. A per-label split would otherwise send the
            # same frame to train for one class and val for another,
            # duplicating the image across split folders on export.
            all_frames = np.unique(
                np.concatenate(
                    [np.asarray(labels[e]["frames"]) for e in entries]
                )
            )
            union_split = train_test_val(
                all_frames,
                training_fraction=training_fraction,
                validation_fraction=validation_fraction,
                random_seed=random_seed,
                buffer=buffer,
                verbose=verbose,
            )
            frame_to_split = {}
            for split_name in ("train", "val", "test"):
                for f in union_split[split_name]:
                    frame_to_split[int(f)] = split_name

            # Derive each label's split by filtering the global assignment
            # to that label's frames. Buffered frames (dropped at block
            # boundaries) map to nothing and are excluded everywhere.
            for entry in entries:
                buckets = {"train": [], "val": [], "test": []}
                for f in labels[entry]["frames"]:
                    split_name = frame_to_split.get(int(f))
                    if split_name is not None:
                        buckets[split_name].append(int(f))
                labels[entry]["frames_split"] = {
                    k: np.array(v, dtype=all_frames.dtype)
                    for k, v in buckets.items()
                }

    def summarize_split(self):
        """Return structured train/val/test split report data.

        See
        :func:`octron.analysis_octron.helpers.split_report.build_split_report`
        for the structure. Call after :meth:`prepare_split` and before
        export (the report reads mask lengths, which export pops).
        """
        from octron.analysis_octron.helpers.split_report import (
            build_split_report,
        )

        if self.label_dict is None:
            raise ValueError(
                "No labels found. Please run prepare_labels() first."
            )
        return build_split_report(self.label_dict)

    def create_training_data_segment(
        self,
        verbose=False,
    ):
        """Create training data for segmentation.

        Exports the training data to the data_path folder. The
        training data consists of images and corresponding label text
        files. The label text files contain the label ID and
        normalized polygon coordinates.

        Parameters
        ----------
        verbose : bool
            Whether to print progress messages

        Yields
        ------
        no_entry : int
            Number of entry processed
        total_label_dict : int
            Total number of entries in label_dict (all json files)
        label : str
            Current label name
        split : str
            Current split (train, val, test)
        frame_no : int
            Current frame number being processed
        total_frames : int
            Total number of frames for the current label


        """
        if self.data_path is None:
            raise ValueError(
                "No data path set. Please set 'project_path' first."
            )
        if self.training_path is None:
            raise ValueError(
                "No training path set. Please set 'project_path' first."
            )
        if self.label_dict is None:
            raise ValueError(
                "No labels found. Please run prepare_labels() first."
            )

        try:
            from PIL import Image
        except ModuleNotFoundError:
            logger.error("Please install PIL first, via pip install pillow")
            return

        # Completeness checks
        for labels in self.label_dict.values():
            for entry in labels:
                if entry == "video" or entry == "video_file_path":
                    continue
                assert "frames" in labels[entry], (
                    "No frame indices (frames) found in labels"
                )
                assert "polygons" in labels[entry], (
                    "No polygons found in labels, run prepare_polygons() first"
                )
                assert "frames_split" in labels[entry], (
                    "No data split found in labels, run prepare_split() first"
                )

        # Create the training root directory
        # If it already exists and overwrite is enabled, delete it
        # and create a new one
        if self.data_path.exists() and self.clean_training_dir:
            shutil.rmtree(self.data_path)
            logger.info(
                f"Removed existing training data directory "
                f"'{self.data_path.as_posix()}'"
            )
        if self.data_path.exists() and not self.clean_training_dir:
            logger.info(
                f"Training data path '{self.data_path.as_posix()}' "
                f"already exists. Using existing directory."
            )
            # Remove any model subdirectories
            if self.training_path / "training" in self.training_path.glob("*"):
                shutil.rmtree(self.training_path / "training")
                logger.info(
                    f"Removed existing model subdirectory "
                    f"'{self.training_path / 'training'}'"
                )
            return
        if not self.data_path.exists():
            self.data_path.mkdir(parents=True, exist_ok=False)
            logger.info(
                f"Created training data directory "
                f"'{self.data_path.as_posix()}'"
            )

        # Create subdirectories for train, val, and test
        # If they already exist, delete them and create new ones
        for split in ["train", "val", "test"]:
            path_to_split = self.data_path / split
            try:
                path_to_split.mkdir(exist_ok=False)
            except FileExistsError:
                shutil.rmtree(path_to_split)
                path_to_split.mkdir()

        #######################################################################################################
        # Export the training data

        for no_entry, (path, labels) in enumerate(
            self.label_dict.items(), start=1
        ):
            path_prefix = Path(path).name
            video_data = labels.pop("video")
            _ = labels.pop("video_file_path")
            for entry in tqdm(
                labels,
                total=len(labels),
                position=0,
                unit="labels",
                leave=True,
                desc=f"Exporting {len(labels)} label(s)",
            ):
                current_label_id = entry
                label = labels[entry]["label"]
                # Extract the size of the masks for normalization later on
                for m in labels[entry]["masks"]:
                    assert m.shape == labels[entry]["masks"][0].shape, (
                        "All masks should have the same shape"
                    )
                _, mask_height, mask_width = labels[entry]["masks"][0].shape

                for split in ["train", "val", "test"]:
                    current_indices = labels[entry]["frames_split"][split]
                    for frame_no, frame_id in tqdm(
                        enumerate(current_indices),
                        total=len(current_indices),
                        desc=f"Exporting {split} frames",
                        position=1,
                        unit="frames",
                        leave=False,
                    ):
                        frame = video_data[frame_id]
                        image_output_path = (
                            self.data_path
                            / split
                            / f"{path_prefix}_{frame_id}.png"
                        )
                        if not image_output_path.exists():
                            # Convert to uint8 if needed
                            if frame.dtype != np.uint8:
                                if frame.max() <= 1.0:
                                    frame_uint8 = (frame * 255).astype(
                                        np.uint8
                                    )
                                else:
                                    frame_uint8 = frame.astype(np.uint8)
                            else:
                                frame_uint8 = frame
                            # Convert to PIL Image
                            img = Image.fromarray(frame_uint8)
                            # Save with specific options for higher quality
                            img.save(
                                image_output_path,
                                format="PNG",
                                compress_level=0,  # 0-9, lower=higher quality
                                optimize=True,
                            )

                        # Create the label text file with the correct format
                        with open(
                            self.data_path
                            / split
                            / f"{path_prefix}_{frame_id}.txt",
                            "a",
                        ) as f:
                            for polygon in labels[entry]["polygons"][frame_id]:
                                f.write(f"{current_label_id}")
                                # Write each coordinate pair as
                                # normalized coordinate to txt
                                for point in polygon:
                                    f.write(
                                        f" {point[0] / mask_width} "
                                        f"{point[1] / mask_height}"
                                    )
                                f.write("\n")

                        # Yield, to update the progress bar
                        yield (
                            (
                                no_entry,
                                len(self.label_dict),
                                label,
                                split,
                                frame_no,
                                len(current_indices),
                            )
                        )

        logger.info(
            f"Segmentation training data exported to "
            f"{self.data_path.as_posix()}"
        )
        return

    def create_training_data_detect(
        self,
        verbose=False,
    ):
        """Create training data for detection (bbox-only).

        Same image export as create_training_data_segment(), but
        writes label files in the ultralytics detection format:
        `class x_center y_center width height`
        (all values normalized to [0, 1]).

        Parameters
        ----------
        verbose : bool
            Whether to print progress messages

        Yields
        ------
        no_entry : int
            Number of entry processed
        total_label_dict : int
            Total number of entries in label_dict (all json files)
        label : str
            Current label name
        split : str
            Current split (train, val, test)
        frame_no : int
            Current frame number being processed
        total_frames : int
            Total number of frames for the current label

        """
        if self.data_path is None:
            raise ValueError(
                "No data path set. Please set 'project_path' first."
            )
        if self.training_path is None:
            raise ValueError(
                "No training path set. Please set 'project_path' first."
            )
        if self.label_dict is None:
            raise ValueError(
                "No labels found. Please run prepare_labels() first."
            )

        try:
            from PIL import Image
        except ModuleNotFoundError:
            logger.error("Please install PIL first, via pip install pillow")
            return

        # Completeness checks
        for labels in self.label_dict.values():
            for entry in labels:
                if entry == "video" or entry == "video_file_path":
                    continue
                assert "frames" in labels[entry], (
                    "No frame indices (frames) found in labels"
                )
                assert "bboxes" in labels[entry], (
                    "No bboxes found in labels, run prepare_bboxes() first"
                )
                assert "frames_split" in labels[entry], (
                    "No data split found in labels, run prepare_split() first"
                )

        # Create the training root directory
        if self.data_path.exists() and self.clean_training_dir:
            shutil.rmtree(self.data_path)
            logger.info(
                f"Removed existing training data directory "
                f"'{self.data_path.as_posix()}'"
            )
        if self.data_path.exists() and not self.clean_training_dir:
            logger.info(
                f"Training data path '{self.data_path.as_posix()}' "
                f"already exists. Using existing directory."
            )
            if self.training_path / "training" in self.training_path.glob("*"):
                shutil.rmtree(self.training_path / "training")
                logger.info(
                    f"Removed existing model subdirectory "
                    f"'{self.training_path / 'training'}'"
                )
            return
        if not self.data_path.exists():
            self.data_path.mkdir(parents=True, exist_ok=False)
            logger.info(
                f"Created training data directory "
                f"'{self.data_path.as_posix()}'"
            )

        # Create subdirectories for train, val, and test
        for split in ["train", "val", "test"]:
            path_to_split = self.data_path / split
            try:
                path_to_split.mkdir(exist_ok=False)
            except FileExistsError:
                shutil.rmtree(path_to_split)
                path_to_split.mkdir()

        #######################################################################################################
        # Export the training data (detection format)

        for no_entry, (path, labels) in enumerate(
            self.label_dict.items(), start=1
        ):
            path_prefix = Path(path).name
            video_data = labels.pop("video")
            _ = labels.pop("video_file_path")
            for entry in tqdm(
                labels,
                total=len(labels),
                position=0,
                unit="labels",
                leave=True,
                desc=f"Exporting {len(labels)} label(s)",
            ):
                current_label_id = entry
                label = labels[entry]["label"]

                for split in ["train", "val", "test"]:
                    current_indices = labels[entry]["frames_split"][split]
                    for frame_no, frame_id in tqdm(
                        enumerate(current_indices),
                        total=len(current_indices),
                        desc=f"Exporting {split} frames",
                        position=1,
                        unit="frames",
                        leave=False,
                    ):
                        frame = video_data[frame_id]
                        image_output_path = (
                            self.data_path
                            / split
                            / f"{path_prefix}_{frame_id}.png"
                        )
                        if not image_output_path.exists():
                            if frame.dtype != np.uint8:
                                if frame.max() <= 1.0:
                                    frame_uint8 = (frame * 255).astype(
                                        np.uint8
                                    )
                                else:
                                    frame_uint8 = frame.astype(np.uint8)
                            else:
                                frame_uint8 = frame
                            img = Image.fromarray(frame_uint8)
                            img.save(
                                image_output_path,
                                format="PNG",
                                compress_level=0,
                                optimize=True,
                            )

                        # Write label file in ultralytics detection format:
                        # class x_center y_center width height (all normalized)
                        with open(
                            self.data_path
                            / split
                            / f"{path_prefix}_{frame_id}.txt",
                            "a",
                        ) as f:
                            for bbox in labels[entry]["bboxes"][frame_id]:
                                x_center, y_center, bbox_w, bbox_h = bbox
                                f.write(
                                    f"{current_label_id} {x_center} "
                                    f"{y_center} {bbox_w} {bbox_h}\n"
                                )

                        yield (
                            no_entry,
                            len(self.label_dict),
                            label,
                            split,
                            frame_no,
                            len(current_indices),
                        )

        logger.info(
            f"Detection training data exported to {self.data_path.as_posix()}"
        )
        return

    def create_training_data(self, verbose=False):
        """Export training data, dispatching on ``self.train_mode``.

        Runs :meth:`create_training_data_detect` for ``'detect'`` and
        :meth:`create_training_data_segment` otherwise (``'segment'``),
        so CLI and GUI select the export once, here, instead of
        duplicating the mode branch. Yields the same progress tuples
        ``(no_entry, total, label, split, frame_no, total_frames)`` as the
        underlying method.
        """
        if self.train_mode == "detect":
            yield from self.create_training_data_detect(verbose=verbose)
        else:
            yield from self.create_training_data_segment(verbose=verbose)

    def write_analysis_config(
        self,
        train_path="train",
        val_path="val",
        test_path="test",
        train_mode="segment",
    ):
        """Write the training configuration file.

        Parameters
        ----------
        train_path : str
            Path to training data (subfolder of self.data_path)
        val_path : str
            Path to validation data (subfolder of self.data_path)
        test_path : str
            Path to test data (subfolder of self.data_path)
        train_mode : str
            Training mode, either 'segment' or 'detect'.

        """
        if self.label_dict is None:
            raise ValueError("No labels found.")

        dataset_path = self.data_path
        assert dataset_path is not None, (
            "Data path not set. Please set 'project_path' first."
        )
        assert dataset_path.exists(), (
            f"Dataset path not found at {dataset_path}"
        )
        assert dataset_path.is_dir(), (
            f"Dataset path should be a directory, but found a file "
            f"at {dataset_path}"
        )

        if len(list(dataset_path.glob("*"))) <= 1:
            raise FileNotFoundError(
                f"No training data found in {dataset_path.as_posix()}. "
                f"Please generate training data first."
            )
        if (
            not (dataset_path / "train").exists()
            or not (dataset_path / "val").exists()
            or not (dataset_path / "test").exists()
        ):
            raise FileNotFoundError(
                "Training data not found (train/val/test). "
                "Please generate training data first."
            )

        # Get label names from the object organizer
        label_id_label_dict = {}
        for labels in self.label_dict.values():
            for entry in labels:
                if entry == "video" or entry == "video_file_path":
                    continue
                if entry in label_id_label_dict:
                    assert (
                        label_id_label_dict[entry] == labels[entry]["label"]
                    ), (
                        f"Label mismatch for {entry}: "
                        f"{label_id_label_dict[entry]} vs "
                        f"{labels[entry]['label']}"
                    )
                else:
                    label_id_label_dict[entry] = labels[entry]["label"]

        ######## Write the YAML config
        self.config_path = dataset_path / "ultralytics_config.yaml"

        # Create the config dictionary
        config = {
            "path": str(dataset_path),
            "train": train_path,
            "test": test_path,
            "val": val_path,
            "names": label_id_label_dict,
            "train_mode": train_mode,
        }
        header = (
            f"# OCTRON training config\n# Last edited on {datetime.now()}\n\n"
        )

        # Write to file
        with open(self.config_path, "w") as f:
            f.write(header)
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)

        logger.info(
            f"Training config saved to '{self.config_path.as_posix()}'"
        )

    ##### TRAINING AND INFERENCE #######################################
    def resolve_model_name(self, model_name):
        """Resolve a model name to its canonical key in ``self.models_dict``.

        Matching is case-insensitive (e.g. 'yolo11m' -> 'YOLO11m'), and enum
        members (with a ``.value``, such as Typer choices) are accepted.

        Returns
        -------
        str or None
            The canonical models_dict key, or None if there is no match.

        """
        model_str = (
            model_name.value
            if hasattr(model_name, "value")
            else str(model_name)
        )
        if model_str in self.models_dict:
            return model_str
        model_lower = model_str.lower()
        return next(
            (k for k in self.models_dict if k.lower() == model_lower), None
        )

    def supports_task(self, model_name, train_mode):
        """Return whether a catalog model supports the requested task.

        Capability is read from the catalog variant for that task: a
        non-empty ``model_path_detect`` (for ``'detect'``) or
        ``model_path_seg`` (for ``'segment'``) means the task is
        supported. Names that do not resolve to a catalog entry return
        ``True`` — the check is a capability filter, not a name
        validator, so unknown/file-path inputs defer to the loader.
        """
        resolved = self.resolve_model_name(model_name)
        if resolved is None:
            return True
        variant_key = (
            "model_path_detect" if train_mode == "detect" else "model_path_seg"
        )
        return bool(self.models_dict[resolved].get(variant_key))

    @staticmethod
    def _loader_for_model_type(model_type):
        """Return the ultralytics model class for a normalized model_type.

        Maps a normalized ``model_type`` (from :meth:`get_model_info`) to
        its ultralytics loader class. Unknown/absent types fall back to
        ``YOLO``. Add an entry here (plus a catalog entry) to support a
        new model class.
        """
        from ultralytics import RTDETR, YOLO

        loaders = {"rtdetr": RTDETR, "analysis": YOLO}
        return loaders.get(model_type or "analysis", YOLO)

    @staticmethod
    def _patch_ultralytics_tb_graph():
        """Skip ultralytics' TensorBoard model-graph trace for RT-DETR.

        ultralytics logs the model graph once at train start via
        ``_log_tensorboard_graph``, which is decorated with
        ``@smart_inference_mode`` and traces the real model under
        ``torch.inference_mode()``. For RT-DETR that traced forward
        caches the decoder's ``anchors``/``valid_mask`` as inference
        tensors, so the first training backward raises "Inference
        tensors cannot be saved for backward" (ultralytics#23359).

        Toggling ``SETTINGS['tensorboard']`` at runtime cannot fix this
        (the callback's enabled-state is frozen when the module is first
        imported). Instead we wrap ``_log_tensorboard_graph`` so it is a
        no-op for RT-DETR models, leaving YOLO graph logging and all
        scalar logging untouched. Installed once (idempotent); the
        wrapper is resolved by name at call time so it applies
        regardless of import order.
        """
        try:
            from ultralytics.utils.callbacks import tensorboard as _tb
        except Exception:
            return
        if getattr(_tb, "_octron_rtdetr_graph_patch", False):
            return
        original = getattr(_tb, "_log_tensorboard_graph", None)
        if original is None:
            return

        def _skip_graph_for_rtdetr(trainer, _original=original):
            try:
                is_rtdetr = any(
                    type(m).__name__ == "RTDETRDecoder"
                    for m in trainer.model.modules()
                )
            except Exception:
                is_rtdetr = False
            if is_rtdetr:
                logger.info(
                    "RT-DETR: skipping ultralytics TensorBoard "
                    "model-graph trace (its inference-mode forward "
                    "would poison the decoder and crash training)."
                )
                return None
            return _original(trainer)

        _tb._log_tensorboard_graph = _skip_graph_for_rtdetr
        _tb._octron_rtdetr_graph_patch = True

    @staticmethod
    def _patch_ultralytics_mlflow_artifacts():
        """Stop the ultralytics MLflow callback from duplicating outputs.

        ultralytics' MLflow ``on_train_end`` copies the whole ``weights``
        directory (best/last/epoch checkpoints) *and* every result plot,
        CSV and YAML from ``save_dir`` into the MLflow artifact store —
        duplicating files that ultralytics already wrote to OCTRON's
        training folder (RT-DETR checkpoints alone are ~63 MB each). Only
        the logged *metrics* (loss/mAP/lr curves) are needed in MLflow
        for the dashboard, and those are logged separately per epoch.

        Replace ``on_train_end`` with one that just closes the run (no
        artifact copy), leaving per-epoch metric logging untouched. The
        module's ``callbacks`` dict is patched in place so the trainer
        picks up the replacement at init (see
        ``add_integration_callbacks``); installed once (idempotent).
        """
        try:
            from ultralytics.utils.callbacks import mlflow as _mlf
        except Exception:
            return
        if getattr(_mlf, "_octron_no_artifact_patch", False):
            return
        cbs = getattr(_mlf, "callbacks", None)
        # Empty when the MLflow integration is disabled/unavailable; then
        # there is nothing (and no duplication) to patch.
        if not isinstance(cbs, dict) or "on_train_end" not in cbs:
            return

        def _end_run_without_artifacts(trainer, status="FINISHED"):
            """Close the MLflow run without copying training outputs."""
            try:
                import mlflow as _mlflow
            except Exception:
                return
            keep_active = (
                os.environ.get("MLFLOW_KEEP_RUN_ACTIVE", "False").lower()
                == "true"
            )
            if not keep_active and _mlflow.active_run() is not None:
                _mlflow.end_run(status=status)

        _mlf.on_train_end = _end_run_without_artifacts
        cbs["on_train_end"] = _end_run_without_artifacts
        _mlf._octron_no_artifact_patch = True
        logger.info(
            "MLflow: not duplicating weights/plots into the artifact "
            "store (they remain in the training folder); logging "
            "metrics/curves only."
        )

    def load_model(
        self, model_name_path, train_mode="segment", model_info=None
    ):
        """Load a prediction model, selecting the right ultralytics class.

        The loader class (``YOLO`` vs ``RTDETR``) is inferred from the
        weights themselves (via :meth:`get_model_info`), never the
        filename, so it works for catalog base weights and trained
        checkpoints alike.

        Parameters
        ----------
        model_name_path : str or Path
            Path to the model to load, or name of the model to load
            (e.g. 'YOLO11m'). When loading from the catalog, the correct
            variant (seg or detect) is selected based on train_mode; a
            model that does not support the requested task (empty
            variant) raises a ValueError.
        train_mode : str
            'segment' or 'detect'. Determines which catalog variant to
            load (model_path_seg vs model_path_detect).
        model_info : dict, optional
            A precomputed :meth:`get_model_info` result for a checkpoint
            on disk, used to avoid re-reading it (e.g. by predict_batch
            across many videos). When None it is computed from the
            resolved weights. Used only to pick the loader class.

        Returns
        -------
        model : YOLO or RTDETR
            The loaded ultralytics model (class chosen from the weights).

        """
        # Configure ultralytics settings
        if not hasattr(self, "training_path") or self.training_path is None:
            pass
        else:
            # OCTRON logs training with MLflow (local, no account),
            # replacing the previous TensorBoard integration. Enable the
            # ultralytics MLflow callback and disable TensorBoard (whose
            # model-graph trace also crashes RT-DETR; see
            # _patch_ultralytics_tb_graph). Only update keys that exist in
            # the installed ultralytics version — some keys (e.g. 'hub')
            # have been removed in recent releases.
            desired_settings = {
                "sync": False,
                "mlflow": True,
                "tensorboard": False,
                "runs_dir": self.training_path.as_posix(),
            }
            valid_settings = {
                k: v
                for k, v in desired_settings.items()
                if k in self.analysis_settings
            }
            if valid_settings:
                self.analysis_settings.update(valid_settings)
            # Point the ultralytics MLflow callback at a per-project,
            # local file store so training runs are logged there and
            # launch_training_logger() can serve the same location.
            os.environ["MLFLOW_TRACKING_URI"] = str(
                self.training_path / "mlflow"
            )
            # MLflow >=3 puts the plain filesystem store in "maintenance
            # mode" and raises unless this opt-in is set. OCTRON uses a
            # local per-project file store on purpose (single folder, no
            # database/account), so opt in. The MLflow UI subprocess
            # launched later inherits this env var.
            os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
        # Resolve the weights path and the model_info used to pick the
        # loader class. A path that exists on disk is a checkpoint
        # (trained model, resume, or predict); otherwise the name is
        # resolved against the catalog.
        try:
            is_file = Path(model_name_path).exists()
        except (TypeError, OSError):
            is_file = False

        if is_file:
            # Infer the loader from the checkpoint itself unless the
            # caller already computed it (e.g. predict_batch).
            if model_info is None:
                model_info = self.get_model_info(model_name_path)
        else:
            # Not a file on disk — resolve the catalog name
            # case-insensitively (e.g. 'yolo11m' -> 'YOLO11m') so callers
            # need not match YAML casing.
            resolved = self.resolve_model_name(model_name_path)
            if resolved is None:
                raise ValueError(
                    f"Unknown model '{model_name_path}': not an "
                    f"existing file and not in the model catalog. "
                    f"Available: {sorted(self.models_dict)}"
                )
            model_key = (
                "model_path_detect"
                if train_mode == "detect"
                else "model_path_seg"
            )
            model_filename = self.models_dict[resolved].get(model_key)
            if not model_filename:
                # The requested task is unsupported by this model
                # (empty variant in the catalog).
                task_label = (
                    "detection" if train_mode == "detect" else "segmentation"
                )
                other_label = (
                    "segmentation" if train_mode == "detect" else "detection"
                )
                model_display = self.models_dict[resolved].get(
                    "name", resolved
                )
                raise ValueError(
                    f"Model '{model_display}' does not support "
                    f"{task_label}; use {other_label} mode or pick a "
                    f"{task_label}-capable model."
                )
            # Weights are loaded from the per-user cache (see
            # config.get_analysis_models_dir), where check_analysis_models
            # downloads them.
            from octron import config as _octron_config

            model_name_path = (
                _octron_config.get_analysis_models_dir() / model_filename
            )
            # Pick the loader from the resolved weight file itself.
            model_info = self.get_model_info(model_name_path)

        model_type = (model_info or {}).get("model_type") or "analysis"
        loader_cls = self._loader_for_model_type(model_type)
        model = loader_cls(model_name_path)
        logger.info(
            f"Model loaded from '{Path(model_name_path).as_posix()}' "
            f"(mode: {train_mode}, loader: {loader_cls.__name__})"
        )
        self.model = model
        return model

    def _read_checkpoint_state(self, checkpoint_path):
        """Read a training checkpoint and return ``(epoch, imgsz, error)``.

        Parameters
        ----------
        checkpoint_path : str or Path
            Path to an ultralytics ``last.pt`` checkpoint.

        Returns
        -------
        epoch : int or None
            The checkpoint epoch (ultralytics stores ``-1`` for a completed
            run), or None when the checkpoint could not be read.
        imgsz : int or None
            Image size recovered from the checkpoint's ``train_args``. When the
            stored value is missing/invalid (<= 0) it is recomputed from the
            training images. None when recovery failed.
        error : str or None
            None on success, else a human-readable reason.

        """
        import torch

        try:
            ckpt = torch.load(
                checkpoint_path, map_location="cpu", weights_only=False
            )
        except Exception as e:
            return (
                None,
                None,
                f"Could not read checkpoint '{checkpoint_path}': {e}",
            )
        epoch = ckpt.get("epoch", -1)
        train_args = ckpt.get("train_args", {}) or {}
        if "imgsz" not in train_args:
            return (
                epoch,
                None,
                (
                    "Checkpoint does not contain image size info. "
                    "Cannot continue from checkpoint."
                ),
            )
        # ultralytics stores imgsz as an int or occasionally as a list
        # (e.g. [640]) depending on version — handle both.
        raw_imgsz = train_args["imgsz"]
        if isinstance(raw_imgsz, (list, tuple)):
            raw_imgsz = raw_imgsz[0]
        try:
            imgsz = int(raw_imgsz)
        except (TypeError, ValueError):
            imgsz = 0
        if imgsz <= 0:
            # imgsz was corrupted (e.g. by a previous bad resume) — recompute
            # from the actual training images so the scale the model was
            # originally trained on is exactly preserved.
            avg_h, avg_w, _, _ = self._find_train_image_size(self.data_path)
            largest = max(avg_h, avg_w)
            imgsz = int(((largest + 31) // 32) * 32)
            logger.warning(
                f"Checkpoint imgsz was {raw_imgsz!r} (invalid). "
                f"Recomputed from training data: imgsz={imgsz}"
            )
        return epoch, imgsz, None

    def resolve_resume_state(self, resume=False, overwrite=False):
        """Decide how to (re)start training: fresh, resume, or init.

        Centralises the resume/overwrite decision so the CLI and GUI behave
        identically. ``overwrite`` always wins (train from scratch). A strict
        resume is only possible for an interrupted run; a *completed* run
        (checkpoint ``epoch == -1``) instead initialises a new run from
        ``last.pt``. Image size is recovered from the checkpoint for both
        resume and init.

        Parameters
        ----------
        resume : bool
            Whether the user requested to resume/continue training.
        overwrite : bool
            Whether the user requested to retrain from scratch.

        Returns
        -------
        dict
            ``action`` : one of ``'fresh'``, ``'resume'``,
            ``'init_from_checkpoint'``, ``'completed'``, ``'error'``.
            ``checkpoint`` : Path to ``last.pt`` for resume/init, else
            None.
            ``imgsz`` : int recovered from the checkpoint for
            resume/init, else None.
            ``message`` : human-readable explanation for logs/UI.

        """
        training_dir = self.training_path / "training"
        best_pt = training_dir / "weights" / "best.pt"
        last_pt = training_dir / "weights" / "last.pt"

        # Overwrite always wins over resume/existing state: train
        # from scratch.
        if overwrite:
            return {
                "action": "fresh",
                "checkpoint": None,
                "imgsz": None,
                "message": (
                    "Overwrite requested: training a new model from scratch."
                ),
            }

        if resume:
            if not last_pt.exists():
                return {
                    "action": "fresh",
                    "checkpoint": None,
                    "imgsz": None,
                    "message": (
                        "Resume requested but no interrupted run "
                        "(last.pt) found; starting fresh."
                    ),
                }
            epoch, imgsz, error = self._read_checkpoint_state(last_pt)
            if error is not None:
                return {
                    "action": "error",
                    "checkpoint": last_pt,
                    "imgsz": None,
                    "message": error,
                }
            if epoch == -1:
                # Completed run: strict resume is not possible, but
                # we can continue training by initialising a new run
                # from last.pt.
                return {
                    "action": "init_from_checkpoint",
                    "checkpoint": last_pt,
                    "imgsz": imgsz,
                    "message": (
                        f"Checkpoint '{last_pt.name}' is from a "
                        f"completed run; initialising a new run "
                        f"from it (imgsz={imgsz}) rather than a "
                        f"strict resume."
                    ),
                }
            return {
                "action": "resume",
                "checkpoint": last_pt,
                "imgsz": imgsz,
                "message": (
                    f"Resuming interrupted run from '{last_pt.name}' "
                    f"(epoch {epoch}, imgsz={imgsz})."
                ),
            }

        # Neither resume nor overwrite: refuse if a finished model
        # already exists.
        if best_pt.exists():
            return {
                "action": "completed",
                "checkpoint": best_pt,
                "imgsz": None,
                "message": (
                    f"A trained model already exists at '{best_pt}'. "
                    f"Use overwrite to retrain from scratch, or "
                    f"resume to continue training."
                ),
            }
        return {
            "action": "fresh",
            "checkpoint": None,
            "imgsz": None,
            "message": (
                "No existing model found; training a new model from scratch."
            ),
        }

    def _resolve_batch_size(self, imgsz, device):
        """Return a training batch size, caching AutoBatch results for CUDA.

        AutoBatch (CUDA memory profiling) runs only for device='cuda';
        CUDA results are cached at
        <project>/model/autobatch_cache.json keyed by model
        architecture, image size, and GPU name, so repeated runs on
        the same hardware skip the search. Both the CLI and GUI go
        through here.

        If the CUDA search fails (e.g. profiling a large "imgsz" on a small
        GPU runs out of memory), ultralytics returns its own default (16) -
        larger than the sizes that just failed - so that case is replaced with
        a safe batch of 1 and not cached.
        """
        if device != "cuda":
            # Avoid CUDA-only AutoBatch profiling on CPU/MPS; let ultralytics
            # pick a safe default for these devices.
            return -1
        _SAFE_BATCH = 1  # guaranteed-to-fit fallback when profiling fails
        _ULTRA_DEFAULT_BATCH = (
            16  # what ultralytics returns when AutoBatch fails
        )
        # AutoBatch targets 60% of VRAM and profiles a single-object
        # forward/backward pass, so it is optimistic for real segmentation
        # training (mask head, many objects, EMA, val, augmentation). A batch
        # that "fits" while profiling can then OOM on the first real step;
        # ultralytics reacts by auto-reducing the batch and retrying, which
        # can *hang* (a dataloader-worker deadlock after a CUDA OOM) rather
        # than recover. Stay out of that path: profile against a smaller
        # memory fraction and keep extra headroom on the result.
        _AUTOBATCH_FRACTION = 0.5  # profile against 50% VRAM (default 0.6)
        _BATCH_SAFETY_MARGIN = 0.7  # keep 30% headroom on the result
        import torch

        try:
            gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            gpu_name = "cuda"
        # Warn early when the image size is large for the available VRAM.
        try:
            total_gb = torch.cuda.get_device_properties(0).total_memory / (
                1024**3
            )
        except Exception:
            total_gb = None
        if total_gb is not None and imgsz >= 1024 and total_gb < 12:
            logger.warning(
                f"imgsz={imgsz} is large for a {total_gb:.0f} GB GPU "
                f"({gpu_name}); training may run out of memory - "
                f"consider a smaller image size (e.g. 640)."
            )
        arch = self.model.model.__class__.__name__
        # Include the AutoBatch tuning in the key so changing the fraction/
        # margin (or upgrading from an older, less conservative heuristic)
        # invalidates stale cached batch sizes automatically.
        cache_key = (
            f"{arch}_{imgsz}_cuda_{gpu_name}"
            f"_f{_AUTOBATCH_FRACTION}_m{_BATCH_SAFETY_MARGIN}"
        )
        cache_path = self.training_path / "autobatch_cache.json"
        cache = {}
        if cache_path.exists():
            try:
                with open(cache_path) as f:
                    cache = json.load(f)
            except Exception:
                cache = {}
        if cache_key in cache:
            batch = cache[cache_key]
            logger.info(
                f"AutoBatch: using cached batch size {batch} for "
                f"{gpu_name} (imgsz={imgsz})"
            )
            return batch
        logger.info(
            "AutoBatch: running batch size search (result will be cached) ..."
        )
        try:
            from ultralytics.utils.autobatch import check_train_batch_size

            # Profile on the GPU so AutoBatch measures real CUDA memory.
            # Passing batch=<0..1> makes ultralytics use it as the memory
            # fraction instead of its optimistic 0.6 default.
            self.model.model.to("cuda")
            batch = check_train_batch_size(
                self.model.model,
                imgsz=imgsz,
                amp=True,
                batch=_AUTOBATCH_FRACTION,
            )
        except Exception as e:
            logger.warning(
                f"AutoBatch search failed ({e}); using a safe batch "
                f"size of {_SAFE_BATCH}."
            )
            return _SAFE_BATCH
        # ultralytics swallows a profiling OOM and returns its default batch
        # (16), which is larger than the sizes that just failed. On a small GPU
        # treat that as a failed search: use a safe batch of 1 and don't cache.
        if not batch or (
            batch == _ULTRA_DEFAULT_BATCH
            and (total_gb is None or total_gb < 12)
        ):
            logger.warning(
                f"AutoBatch could not find a fitting batch size for "
                f"imgsz={imgsz} on {gpu_name} (profiling likely ran "
                f"out of memory); using a safe batch size of "
                f"{_SAFE_BATCH}. Consider a smaller image size "
                f"(e.g. 640)."
            )
            return _SAFE_BATCH
        # Extra headroom on top of the reduced fraction: AutoBatch's linear
        # fit sits right at the memory ceiling, so back the batch off a bit
        # more so it actually fits real training (never below the safe min).
        batch = max(_SAFE_BATCH, int(batch * _BATCH_SAFETY_MARGIN))
        cache[cache_key] = batch
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(cache_path, "w") as f:
                json.dump(cache, f)
            logger.info(
                f"AutoBatch: batch size {batch} cached to "
                f"{cache_path.as_posix()}"
            )
        except Exception as e:
            logger.warning(f"Could not write AutoBatch cache: {e}")
        return batch

    def load_model_args(self, model_name_path):
        """Load the model args.yaml (model training settings).

        This file is supposed to be one level up of the "weights"
        folder for custom trained models.

        Parameters
        ----------
        model_name_path : str or Path
            Path to the model to load, or name of the model to load

        Returns
        -------
        args : dict
            Dictionary containing the model arguments
            Returns None if the args.yaml file is not found

        """
        model_name_path = Path(model_name_path)

        assert model_name_path.exists(), (
            f"Model path {model_name_path} does not exist."
        )
        model_parent_path = model_name_path.parent.parent
        args = list(model_parent_path.glob("args.yaml"))
        if len(args) > 0:
            args = args[0]
            # Read yaml as dict
            with open(args) as f:
                args = yaml.safe_load(f)
        else:
            args = None

        return args

    @staticmethod
    def _find_train_image_size(data_path, max_samples=500):
        """Find whether rectangular or square training images are used.

        This determines the rect parameter and the correct imgsz for
        training.

        Samples up to *max_samples* images across all subdirectories so that
        the decision is robust even when multiple datasets contribute images
        with different aspect ratios.

        Returns
        -------
        height : float
            Average height of the sampled images.
        width : float
            Average width of the sampled images.
        rect : bool
            True only if ALL sampled images are landscape (width > height).
            False otherwise — including mixed or portrait datasets — because
            of an ultralytics dataloader bug that does not permit rectangular
            (non-square) batches when height > width.
            TODO: Re-evaluate this with updates of ultralytics.
            Current version: 8.4.48
            (As of 8.4.48, the rect=portrait/square crash bug is
            still present.)

        """
        data_path = Path(data_path)
        assert data_path.exists(), f"Data path {data_path} does not exist."
        png_files = list(data_path.glob("**/*.png"))
        if len(png_files) == 0:
            raise FileNotFoundError(
                f"No .png files found in {data_path.as_posix()}"
            )
        logger.debug(f"Found {len(png_files)} png files")
        samples = random.sample(png_files, min(max_samples, len(png_files)))

        widths, heights = [], []
        for fpath in samples:
            # Read width/height directly from PNG IHDR chunk (bytes 16-23)
            # PIL.Image.open() per file is very slow for large datasets.
            with open(fpath, "rb") as f:
                f.seek(16)
                w, h = struct.unpack(">II", f.read(8))
            widths.append(w)
            heights.append(h)

        avg_h = sum(heights) / len(heights)
        avg_w = sum(widths) / len(widths)

        # rect=True only when EVERY sampled image is landscape.
        # Any portrait or square image forces rect=False (ultralytics bug).
        all_landscape = all(
            w > h for w, h in zip(widths, heights, strict=False)
        )
        rect = all_landscape

        # Check whether all sampled images share a single aspect ratio.
        # copy_paste / mixup are only unsafe when rect=True creates *multiple*
        # batch shape groups (one per distinct ratio). Round to 2 d.p. so that
        # e.g. 1920x1080 and 1280x720 (both 1.78) are treated as identical.
        unique_ratios = {
            round(w / h, 2) for w, h in zip(widths, heights, strict=False)
        }
        uniform_aspect_ratio = len(unique_ratios) == 1

        return avg_h, avg_w, rect, uniform_aspect_ratio

    def train(
        self,
        device="cpu",
        imagesz=640,
        epochs=30,
        save_period=15,
        train_mode="segment",
        resume=False,
        batch=-1,
    ):
        """Train the model with epoch progress updates.

        Parameters
        ----------
        device : str
            Device to use ('cpu', 'cuda', 'mps')
        imagesz : int
            Model image size
        epochs : int
            Number of epochs to train for
        save_period : int
            Save model every n epochs
        train_mode : str
            'segment' or 'detect'. Controls mode and seg-specific parameters.
        resume : bool
            If True, resume training from the loaded checkpoint (last.pt).
            Most training parameters are restored from the checkpoint.
        batch : int
            Training batch size. -1 resolves a cached AutoBatch size
            for CUDA, or lets ultralytics pick a safe default for
            CPU/MPS.

        Yields
        ------
        dict
            Progress information including:
            - epoch: Current epoch
            - total_epochs: Total number of epochs
            - epoch_time: Time taken for current epoch
            - estimated_finish_time: Estimated finish time

        """
        if self.model is None:
            raise RuntimeError("😵 No model loaded!")
        if not hasattr(self.model, "train") or self.model.train is None:
            # This happens if a non-ultralytics-compliant model is loaded
            # somehow
            raise AttributeError(
                'The loaded model does not have a "train()" method.'
            )

        # RT-DETR is detection-only; refuse a segmentation run. The GUI
        # menu and CLI already guard this, but keep a core safety net.
        from ultralytics import RTDETR

        if train_mode == "segment" and isinstance(self.model, RTDETR):
            raise ValueError(
                "The loaded model is RT-DETR, which is detection-only "
                "and cannot be trained in segmentation mode. Switch to "
                "detection mode or choose a segmentation-capable model."
            )

        # Clear any existing callbacks
        if hasattr(self.model, "callbacks"):
            for callback_name in [
                "on_fit_epoch_end",
                "on_train_start",
                "on_train_end",
            ]:
                if callback_name in self.model.callbacks:
                    self.model.callbacks.pop(callback_name, None)

        # Setup a queue to receive yielded values from the callback
        progress_queue = queue.Queue()

        # Track last epoch seen to avoid duplicates
        last_epoch_reported = -1
        final_total_epochs = None

        # Internal callback to capture training progress
        def _on_fit_epoch_end(trainer):
            nonlocal last_epoch_reported
            nonlocal final_total_epochs
            current_epoch = trainer.epoch + 1

            # Skip if we already reported this epoch (prevents duplicates)
            if current_epoch <= last_epoch_reported:
                return

            last_epoch_reported = current_epoch

            # Calculate progress information
            epoch_time = trainer.epoch_time
            total_epochs_current = (
                final_total_epochs
                if final_total_epochs is not None
                else epochs
            )
            remaining_time = epoch_time * (
                total_epochs_current - current_epoch
            )
            finish_time = time.time() + remaining_time

            # Put the information in the queue
            progress_queue.put(
                {
                    "epoch": current_epoch,
                    "total_epochs": total_epochs_current,
                    "epoch_time": epoch_time,
                    "remaining_time": remaining_time,
                    "finish_time": finish_time,
                }
            )

        # Callback to capture final epoch count on training end
        # (handles early stopping)
        def _on_train_end(trainer):
            nonlocal final_total_epochs
            final_total_epochs = trainer.epoch + 1
            try:
                epoch_time = getattr(trainer, "epoch_time", None)
            except Exception:
                epoch_time = None
            progress_queue.put(
                {
                    "epoch": final_total_epochs,
                    "total_epochs": final_total_epochs,
                    "epoch_time": epoch_time,
                    "remaining_time": 0,
                    "finish_time": time.time(),
                }
            )

        # Remove any stale ultralytics disk-cache .npy files
        # data directory before starting.  ultralytics cache='disk' writes
        # <stem>.npy files alongside source images, and BaseDataset.load_image
        # will silently load any matching .npy it finds — even when
        # cache='disk' is not set — instead of reading the actual
        # image file.  Purging them here ensures a clean cache
        # rebuild each training run.
        if self.data_path and self.data_path.exists():
            stale_npy = list(self.data_path.glob("**/*.npy"))
            if stale_npy:
                logger.warning(
                    f"Found {len(stale_npy)} stale .npy cache "
                    "file(s) in training data directory — removing "
                    "before training starts."
                )
                for f in stale_npy:
                    f.unlink()

        self.model.add_callback("on_fit_epoch_end", _on_fit_epoch_end)
        self.model.add_callback("on_train_end", _on_train_end)

        if self.config_path is None or not self.config_path.exists():
            raise FileNotFoundError("No configuration .yaml file found.")
        if device not in ["cpu", "cuda", "mps"]:
            raise ValueError(f"Invalid device: {device}")
        if device == "mps":
            logger.warning(
                "MPS is not yet fully supported in PyTorch. "
                "Use at your own risk."
            )

        assert imagesz > 0 and imagesz % 32 == 0, (
            "Training image size must be a positive multiple of 32"
        )

        # Resolve a cached AutoBatch size for CUDA when the caller
        # left batch at the -1 sentinel. CPU/MPS keep -1 so
        # ultralytics applies its own safe default without
        # attempting CUDA-only profiling.
        if batch == -1:
            batch = self._resolve_batch_size(imagesz, device)

        # Start training in a separate thread
        training_complete = threading.Event()
        training_error = None

        def run_training():
            # https://docs.ultralytics.com/modes/train/#resuming-interrupted-trainings
            # overlap_mask - https://github.com/ultralytics/ultralytics/issues/3213#issuecomment-2799841153
            nonlocal training_error
            try:
                img_height, img_width, rect, uniform_aspect_ratio = (
                    self._find_train_image_size(self.data_path)
                )
                # Start training
                logger.info(f"Starting training for {epochs} epochs...")
                logger.info(
                    f"Setting rect={rect} based on training image "
                    f"size of {img_width}x{img_height} (wxh)"
                )
                logger.info(f"Using device: {device}")
                logger.info(
                    "################################################################"
                )
                # copy_paste and mixup crash when rect=True AND the
                # dataset contains landscape images with different
                # aspect ratios: ultralytics creates one batch shape
                # group per distinct ratio, and mixing images across
                # groups with different padded heights causes an
                # IndexError.
                # When all images share a single aspect ratio
                # (uniform_aspect_ratio=True) there is only one batch
                # shape group, so mixing is safe.
                # TODO: Re-evaluate this with updates of ultralytics.
                # Current version: 8.4.48
                # (As of 8.4.48, this crash is still present — no
                # upstream fix found.)
                mixed_rect = rect and not uniform_aspect_ratio
                if mixed_rect:
                    logger.warning(
                        "Mixed landscape aspect ratios detected — "
                        "disabling copy_paste and mixup to prevent "
                        "batch shape mismatches (rect=True)."
                    )
                mixup_prob = 0.0 if mixed_rect else 0.25
                copy_paste_prob = 0.0 if mixed_rect else 0.25
                # Build training kwargs — shared between segment and detect
                train_kwargs = dict(
                    data=self.config_path.as_posix()
                    if self.config_path is not None
                    else "",
                    name="training",
                    project=self.training_path.as_posix()
                    if self.training_path is not None
                    else "",
                    mode=train_mode,
                    device=device,
                    optimizer="auto",
                    rect=rect,  # if square training images then rect=False
                    amp=True,
                    cos_lr=True,
                    fraction=1.0,
                    epochs=epochs,
                    imgsz=imagesz,
                    resume=resume,
                    patience=100,
                    plots=True,
                    batch=batch,
                    cache="disk",  # for fast access
                    save=True,
                    save_period=save_period,
                    exist_ok=True,
                    nms=False,
                    # Increasing this for dense scenes - I think it
                    # might affect val too
                    max_det=2000,
                    # Augmentation
                    hsv_v=0.25,
                    hsv_s=0.25,
                    hsv_h=0.25,
                    degrees=180,
                    translate=0.1,
                    perspective=0,
                    scale=0.25,
                    shear=2,
                    flipud=0.5,
                    fliplr=0.5,
                    mosaic=0.25,
                    mixup=mixup_prob,
                    copy_paste=copy_paste_prob,
                    copy_paste_mode="mixup",
                    erasing=0.0,
                )
                # Segmentation-specific parameters
                if train_mode == "segment":
                    # mask_ratio=1 matches the YOLO26 prototype head's design
                    # There seem to still be issues with this in ultralytics.
                    # Issue to watch:
                    # https://github.com/ultralytics/ultralytics/issues/20200#issuecomment-3130376932
                    train_kwargs["mask_ratio"] = 1
                    train_kwargs["overlap_mask"] = True

                # RT-DETR-specific parameters
                if isinstance(self.model, RTDETR):
                    # ultralytics' RTDETRDataset.build_transforms builds a
                    # local lambda that cannot be pickled to DataLoader
                    # worker processes. On 'spawn' start methods (Windows,
                    # macOS) that makes training hang/err at the very first
                    # batch, so force single-process loading there. 'fork'
                    # (Linux) does not pickle the dataset, so the default
                    # workers stay and remain fast. Training images are
                    # disk-cached, so workers=0 is a minor cost.
                    # See ultralytics#22816 (fixed only on recent main).
                    import multiprocessing

                    if (
                        multiprocessing.get_start_method(allow_none=False)
                        != "fork"
                    ):
                        train_kwargs["workers"] = 0
                        logger.info(
                            "RT-DETR on a non-fork start method: setting "
                            "workers=0 to avoid a dataloader deadlock."
                        )
                    # RT-DETR's deformable attention (F.grid_sample) has no
                    # deterministic CUDA backward; ultralytics recommends
                    # deterministic=False for RT-DETR to avoid errors and
                    # throughput loss.
                    train_kwargs["deterministic"] = False
                    # RT-DETR + AMP (float16) is numerically fragile: its
                    # transformer attention can emit inf/NaN that stalls or
                    # breaks the bipartite (Hungarian) matcher on the very
                    # first backward, which presents as a hang at 0/N even
                    # with workers=0 (ultralytics#7594/#21105/#3439). Train
                    # RT-DETR in full precision; it is a small model and
                    # OCTRON users typically have ample VRAM.
                    train_kwargs["amp"] = False
                    logger.info(
                        "RT-DETR: disabling AMP (full-precision training) "
                        "for numerical stability."
                    )
                    # Defensive guard: OCTRON logs with MLflow and disables
                    # TensorBoard, but the TensorBoard callback's enabled
                    # state is frozen at import, so it may still be active
                    # from an earlier import. Its model-graph trace
                    # (_log_tensorboard_graph, @smart_inference_mode) runs
                    # the real model under torch.inference_mode() at train
                    # start and caches the RT-DETR decoder's
                    # anchors/valid_mask as inference tensors, crashing the
                    # first backward ("Inference tensors cannot be saved
                    # for backward", ultralytics#23359). Neutralize that
                    # trace for RT-DETR regardless of TensorBoard state.
                    self._patch_ultralytics_tb_graph()

                # Stop the ultralytics MLflow callback from duplicating
                # training outputs (weights dir + result plots/CSVs) into
                # its artifact store — they already live in the training
                # folder. Per-epoch metrics/curves are still logged.
                self._patch_ultralytics_mlflow_artifacts()

                self.model.train(**train_kwargs)
            except Exception as e:
                training_error = e
            finally:
                # Signal that training is complete
                training_complete.set()

        # Start training thread
        training_thread = threading.Thread(target=run_training)
        training_thread.daemon = True
        training_thread.start()

        try:
            # Monitor progress queue and yield updates until training completes
            while not training_complete.is_set() or not progress_queue.empty():
                try:
                    # Wait for progress info with timeout
                    progress_info = progress_queue.get(timeout=1.0)
                    yield progress_info
                    progress_queue.task_done()
                except queue.Empty:
                    # No progress info available yet, continue waiting
                    pass

            # If there was an error in the training thread, raise it
            if training_error:
                raise training_error
        except KeyboardInterrupt:
            logger.info("Training interrupted by user")

    def launch_training_logger(self):
        """Launch the MLflow tracking UI for the training run in a browser.

        Starts a local ``mlflow ui`` server pointing at OCTRON's
        per-project MLflow file store (set via ``MLFLOW_TRACKING_URI`` in
        :meth:`load_model`) and opens a web browser. MLflow is installed
        via pip if missing. A random port is chosen every time to avoid
        collisions. Runs fully locally — no account or network required.

        Returns
        -------
        bool
            True if the MLflow UI was successfully launched, else False.

        """
        import random

        # Check if mlflow is installed
        if importlib.util.find_spec("mlflow") is None:
            logger.info("MLflow is not installed. Installing now...")
            try:
                subprocess.check_call(
                    [sys.executable, "-m", "pip", "install", "mlflow"]
                )
                logger.info("MLflow installed successfully!")
            except subprocess.CalledProcessError:
                logger.error(
                    "Failed to install MLflow. Please install "
                    "it manually with: pip install mlflow"
                )
                return False

        if self.training_path is None:
            logger.warning("No training path set. Set project_path first.")
            return False

        if not self.training_path.exists():
            logger.warning(
                f"Training path '{self.training_path}' does not exist."
            )
            return False

        # MLflow >=3 gates the filesystem store behind this opt-in, and
        # the UI server opens that store too. The training process sets
        # it in load_model; set it here as well so a standalone launch
        # (and the inherited subprocess env) also works.
        os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
        # Serve the same local file store the ultralytics MLflow callback
        # logs to (MLFLOW_TRACKING_URI, set in load_model).
        tracking_dir = self.training_path / "mlflow"
        tracking_dir.mkdir(parents=True, exist_ok=True)
        try:
            port = random.randint(6000, 7000)
            logger.info(f"Starting MLflow UI on port {port}...")
            mlflow_process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "mlflow",
                    "ui",
                    "--backend-store-uri",
                    str(tracking_dir),
                    "--port",
                    str(port),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )

            # Give it a moment to start up (the MLflow server can take a
            # few seconds to come online).
            time.sleep(5)

            # Check if process is still running
            if mlflow_process.poll() is not None:
                # Process terminated - get error message
                _, stderr = mlflow_process.communicate()
                logger.error(f"Failed to start MLflow UI: {stderr}")
                return False

            # Open web browser
            mlflow_url = f"http://localhost:{port}/"
            logger.info(f"Opening MLflow UI in browser: {mlflow_url}")
            webbrowser.open(mlflow_url, new=1)  # open in a new window

            logger.info("MLflow UI is running.")
            return True

        except Exception as e:
            logger.error(f"Error launching MLflow UI: {e}")
            return False

    def _quit_training_logger_posix(self):
        """Terminate MLflow UI/server processes on Unix-like systems."""
        # Find processes with mlflow in the command
        result = subprocess.run(
            ["ps", "-ef"], capture_output=True, text=True, check=True
        )
        lines = result.stdout.split("\n")
        found_processes = False

        for line in lines:
            if "mlflow" in line.lower():
                # Extract PID and kill
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        pid = int(parts[1])
                        logger.info(
                            f"Terminating MLflow process with PID {pid}"
                        )
                        os.kill(pid, signal.SIGTERM)
                        found_processes = True
                    except (ValueError, ProcessLookupError) as e:
                        logger.error(
                            f"Failed to terminate MLflow process: {e}"
                        )

        if not found_processes:
            logger.info("No MLflow processes found")

    def _quit_training_logger_windows(self):
        """Terminate MLflow UI/server processes on Windows."""
        # Use tasklist and taskkill on Windows
        result = subprocess.run(
            [
                "tasklist",
                "/FI",
                "IMAGENAME eq python.exe",
                "/FO",  # codespell:ignore
                "CSV",
            ],
            capture_output=True,
            text=True,
        )
        found_processes = False

        for line in result.stdout.split("\n"):
            if "mlflow" in line.lower():
                try:
                    parts = line.strip('"').split('","')
                    if len(parts) >= 2:
                        pid = int(parts[1])
                        logger.info(
                            f"Terminating MLflow process with PID {pid}"
                        )
                        subprocess.run(["taskkill", "/F", "/PID", str(pid)])
                        found_processes = True
                except (ValueError, IndexError) as e:
                    logger.error(f"Failed to terminate MLflow process: {e}")

        if not found_processes:
            logger.info("No MLflow processes found")

    def quit_training_logger(self):
        """Find and quit all MLflow UI/server processes.

        Covers both Unix-like systems and Windows platforms.
        """
        logger.info("Stopping any running MLflow processes...")

        try:
            # Check platform-specific approach
            if os.name == "posix":  # Unix-like systems (macOS, Linux)
                self._quit_training_logger_posix()
            elif os.name == "nt":  # Windows
                self._quit_training_logger_windows()
            else:
                logger.warning(f"Unsupported platform: {os.name}")
        except Exception as e:
            logger.error(f"Error when terminating MLflow processes: {e}")

    def validate(self, data=None, device="auto", plots=True):
        """Validate the model.

        Parameters
        ----------
        data : str or Path, optional
            Path to validation data, defaults to the validation set
            in the config
        device : str
            Device to use for inference
        plots : bool
            Whether to generate plots

        Returns
        -------
        metrics : dict
            Validation metrics

        """
        # TODO: Which model to validate
        # Should be able to choose checkpoint, like best, last, etc.

        # if self.model is None:
        #     self.load_model()

        # data_path = data if data else self.config_path
        # print(f"Running validation on {data_path}...")

        # metrics = self.model.val(data=data_path, device=device, plots=plots)

        # print("Validation results:")
        # print(f"Mean Average Precision for boxes: {metrics.box.map}")
        # print(f"Mean Average Precision for masks: {metrics.seg.map}")

        # return metrics
        pass

    @staticmethod
    def get_model_info(model_path):
        """Extract metadata from a trained model checkpoint.

        Used to build the contents of a display tooltip.

        Parameters
        ----------
        model_path : str or Path
            Path to the .pt model file

        Returns
        -------
        dict
            Dictionary with keys: task, model_type, architecture, imgsz,
            epochs, num_classes, class_names, trained_on.  ``model_type``
            is a normalized loader family ('analysis' or 'rtdetr'); the other
            values are None when the information could not be determined.

        """
        import os
        import time as _time
        from pathlib import Path

        import torch

        info = dict(
            task=None,
            model_type="analysis",
            architecture=None,
            imgsz=None,
            epochs=None,
            num_classes=None,
            class_names=None,
            trained_on=None,
        )

        model_path = Path(model_path)
        try:
            ckpt = torch.load(
                model_path, map_location="cpu", weights_only=False
            )
        except Exception as e:
            logger.warning(f"Could not read checkpoint '{model_path}': {e}")
            return info

        train_args = ckpt.get("train_args", {})
        if not isinstance(train_args, dict):
            train_args = {}

        # Model class name from the stored model object, used for both
        # the task fallback and loader selection.
        model_cls_name = (
            type(ckpt["model"]).__name__
            if ckpt.get("model") is not None
            else ""
        )

        # Task
        info["task"] = train_args.get("task")
        if info["task"] is None and model_cls_name:
            if "Segment" in model_cls_name:
                info["task"] = "segment"
            elif "Detect" in model_cls_name:
                info["task"] = "detect"

        # Normalized model family used to pick the ultralytics loader
        # class (see _loader_for_model_type). Derived from the stored
        # model class so it works for both base weights and trained
        # checkpoints; task alone cannot distinguish RT-DETR (its task
        # is also 'detect').
        info["model_type"] = (
            "rtdetr" if "RTDETR" in model_cls_name else "analysis"
        )

        # Architecture / base model (store just the filename, not
        # the full path)
        arch = train_args.get("model")
        if arch:
            # Use PurePosixPath split + backslash split to handle
            # both Unix and Windows paths
            info["architecture"] = (
                str(arch).replace("\\", "/").rsplit("/", 1)[-1]
            )

        # Image size
        imgsz = train_args.get("imgsz")
        if imgsz is not None:
            info["imgsz"] = imgsz

        # Epochs
        info["epochs"] = train_args.get("epochs")

        # Class names & count — try model object first, then top-level 'names'
        names = None
        model_obj = ckpt.get("model", None)
        if model_obj is not None and hasattr(model_obj, "names"):
            names = model_obj.names
        if names is None:
            names = ckpt.get("names")
        if isinstance(names, dict):
            info["class_names"] = list(names.values())
            info["num_classes"] = len(names)
        elif isinstance(names, (list, tuple)):
            info["class_names"] = list(names)
            info["num_classes"] = len(names)

        # Training date from file modification time
        try:
            mtime = os.path.getmtime(model_path)
            info["trained_on"] = _time.strftime(
                "%Y-%m-%d %H:%M", _time.localtime(mtime)
            )
        except OSError:
            pass

        return info

    def find_trained_models(
        self,
        search_path,
        model_parent="model",
        weights_folder="weights",
        model_suffix=".pt",
    ):
        """Find all trained models inside 'weights' directories.

        Looks under the project's 'model' subfolder. This picks up
        .pt files from any training run layout, e.g.
        model/training/weights/, model/training_segmentation/weights/,
        etc.

        Parameters
        ----------
        search_path : str or Path
            Path to the project directory
        model_parent : str
            Name of the top-level model directory inside the project
            (default 'model').
        weights_folder : str
            Name of the directory that contains the .pt checkpoint files
            (default 'weights').
        model_suffix : str
            Suffix of the model files to search for (e.g. '.pt')

        """
        search_path = Path(search_path)
        assert search_path.exists(), (
            f"Search path {search_path} does not exist."
        )
        assert search_path.is_dir(), (
            f"Search path {search_path} is not a directory"
        )

        found_models_project = []

        for dirpath_str, dirnames, filenames in os.walk(
            search_path.as_posix(), topdown=True
        ):
            # Prune directories that cannot contain model weights.
            # This modification happens in-place and affects
            # os.walk's traversal.
            dirnames[:] = [
                d
                for d in dirnames
                if ".zarr" not in d and d != "training_data"
            ]

            current_dir_path = Path(dirpath_str)

            # Match any directory named <weights_folder> that sits
            # somewhere under a <model_parent> ancestor.
            if (
                current_dir_path.name == weights_folder
                and model_parent in current_dir_path.parts
            ):
                for fname in filenames:
                    if fname.endswith(model_suffix):
                        found_models_project.append(current_dir_path / fname)

        return natsorted(found_models_project)

    def map_detection_index(
        self,
        tracker_input,
        tracking_result,
        per_class=True,
        verbose=False,
    ):
        """Map detection indices from tracker results to input indices.

        This is a stupidly convoluted mapping, from tracker results
        back to their original input indices. This has bitten me too
        many times, so I wrote it out. This is particularly important
        for when per_class tracking is activated in BoxMOT.

        Parameters
        ----------
        tracker_input : numpy.ndarray
            Original detection inputs passed to the tracker, shape
            (N, 6+) where each row is
            [x1, y1, x2, y2, confidence, class_id, ...]
        tracking_result : numpy.ndarray
            Results from tracker.update(), shape (M, 8+) where each row is
            [x1, y1, x2, y2, track_id, confidence, class_id, detection_index]
        per_class : bool, default=True
            Whether the tracker was configured to process each class
            independently.
        verbose : bool, default=False
            Print debugging info?

        Returns
        -------
        tuple
            (tracked_ids, tracked_idxs) where:
            - tracked_ids is a list of track IDs from the tracker
            - tracked_idxs is a list of corresponding indices in the
              original tracker_input

        """
        # Sanity checks
        assert isinstance(tracker_input, np.ndarray), (
            "tracker_input must be a numpy array"
        )
        assert isinstance(tracking_result, np.ndarray), (
            "tracking_result must be a numpy array"
        )
        assert tracker_input.shape[1] >= 6, (
            "tracker_input must have at least 6 columns [x1,y1,x2,y2,conf,cls]"
        )
        assert tracking_result.shape[1] >= 8, (
            "tracking_result must have at least 8 columns "
            "[x1,y1,x2,y2,id,conf,cls,idx]"
        )

        tracked_ids = []
        tracked_idxs = []

        if not per_class:
            # Simple case: detection indices directly map to original input
            tracked_ids = tracking_result[:, 4].astype(int).tolist()
            tracked_idxs = tracking_result[:, 7].astype(int).tolist()
            assert all(
                0 <= idx < tracker_input.shape[0] for idx in tracked_idxs
            ), "Detection index out of bounds in non-per-class mode"
        else:
            # Complex case: per-class tracking requires mapping
            # class-specific indices back to global indices
            res_classes = tracking_result[:, 6]
            # Loop over extracted classes
            for res_class in np.unique(res_classes).astype(int):
                # Filter results and inputs by class
                res_filtered = tracking_result[
                    tracking_result[:, 6] == res_class
                ]
                input_filtered = tracker_input[
                    tracker_input[:, 5] == res_class
                ]
                for res_line in res_filtered:
                    track_id = int(res_line[4])
                    tracked_ids.append(track_id)

                    # This is the index of the result in the class
                    # filtered tracker input
                    idx_res = int(res_line[7])
                    if idx_res < 0 or idx_res >= len(input_filtered):
                        raise IndexError(
                            f"Detection index {idx_res} out of bounds "
                            f"for class {res_class} "
                            f"(max: {len(input_filtered) - 1})"
                        )
                    input_line = input_filtered[idx_res]

                    try:
                        # Find the index of this line in the original
                        # input array
                        # This should not be necessary, but I want to
                        # make sure I get the right line ...
                        matches = np.all(
                            np.isclose(
                                tracker_input, input_line, rtol=1e-5, atol=1e-8
                            ),
                            axis=1,
                        )
                        if not np.any(matches):
                            raise ValueError(
                                f"Could not find matching detection "
                                f"for track {track_id}"
                            )

                        tracked_idx = int(np.where(matches)[0][0])
                        tracked_idxs.append(tracked_idx)
                    except Exception as e:
                        raise ValueError(
                            f"Failed to find original index for "
                            f"track {track_id}, class {res_class}: {e}"
                        ) from e

                    logger.debug(
                        f"Matched\n{res_line} with\n"
                        f"{tracker_input[tracked_idx]}"
                    )

        assert len(set(tracked_ids)) == len(tracked_ids), (
            f"Duplicate track IDs found: {tracked_ids}"
        )
        assert len(tracked_ids) == len(tracked_idxs), (
            f"Mismatch between tracked_ids ({len(tracked_ids)}) and "
            f"tracked_idxs ({len(tracked_idxs)})"
        )

        return tracked_ids, tracked_idxs

    def predict_batch(
        self,
        videos,
        model_path,
        device,
        tracker_name=None,
        tracker_cfg_path=None,
        tracker_params=None,
        skip_frames=0,
        one_object_per_label=False,
        region_properties=None,
        extra_properties=None,
        iou_thresh=0.7,
        conf_thresh=0.5,
        opening_radius=0,
        overwrite=False,
        buffer_size=500,
        output_dir=None,
        local_cache_dir=None,
    ):
        """Predict and track objects in multiple videos.

        Parameters
        ----------
        videos : dict, str, Path, or list
            Can be one of:
            - dict: Dictionary of video names to video dictionaries
              with metadata (GUI format)
            - str or Path: Single video file path
            - list: List of video file paths (str or Path)
            When passing paths, video metadata will be automatically probed.
        model_path : str or Path
            Path to the model to use for prediction.
        device : str
            Device to run prediction on ('cpu', 'cuda', etc.)
        tracker_name : str, optional
            Name of the tracker to use (e.g. 'ByteTrack', 'bytetrack',
            'BotSort'). The name is resolved flexibly: exact key
            match, case-insensitive key match, or match on the
            display name field. If the name cannot be resolved, a
            ValueError is raised listing all available trackers.
            Either tracker_name or tracker_cfg_path must be provided.
        tracker_cfg_path : str or Path, optional
            Path to a boxmot tracker config YAML file. Use this to
            supply a custom or manually edited tracker configuration.
            When provided, this takes priority over tracker_name.
        tracker_params : dict, optional
            Dictionary of tracker parameter overrides. These are
            applied on top of the resolved tracker configuration,
            updating only the 'current_value' of matching parameters.
            For example: {'det_thresh': 0.5, 'max_age': 100}.
            Unknown parameter names are ignored with a warning.
        skip_frames : int
            Number of frames to skip between predictions.
        one_object_per_label : bool
            Whether to track only one object per label. ("1 subject" in GUI)
            If True, only the first detected object of each label
            will be tracked and if more than one object is detected,
            only the first one with the highest confidence will be
            kept. Defaults to False.
        region_properties : list or tuple, optional
            List of region properties to extract from segmentation
            masks via skimage.measure.regionprops_table (e.g.
            ['area', 'eccentricity', 'solidity']).
            'centroid' and 'label' are always included internally.
            If None (default), no regionprops extraction is performed
            (bbox-only mode).
            See DEFAULT_REGION_PROPERTIES in constants.py for the standard set.
            See https://scikit-image.org/docs/stable/api/skimage.measure.html
            (regionprops_table section).
        extra_properties : tuple of callables, optional
            Custom measurement functions passed to
            skimage.measure.regionprops_table. Each function must
            accept a region mask as first argument. If the function
            requires pixel intensities, it must accept
            intensity_image as second argument.
            The function's __name__ becomes the column name in the output CSV.
            Example::

                def mean_brightness(regionmask, intensity_image):
                    return np.mean(intensity_image[regionmask])

                predict_batch(..., extra_properties=(mean_brightness,))
        iou_thresh : float
            IOU threshold for detection
        conf_thresh : float
            Confidence threshold for detection
        opening_radius : int
            Radius for morphological opening operation on masks to
            remove noise.
        overwrite : bool
            Whether to overwrite existing prediction results
        buffer_size : int, default=500
            Number of frames to buffer before writing masks to zarr arrays
        output_dir : str or Path, optional
            Root directory under which octron_predictions/ folders are written.
            Defaults to alongside each video file when None.
        local_cache_dir : str or Path, optional
            Local directory to stage prediction output before moving it to
            its final destination. Takes precedence over the
            ``prediction_cache_dir`` setting in config.yaml. Off when both
            are None.

        Yields
        ------
        dict
            Progress information including:
            - stage: Current stage ('initializing', 'processing')
            - video_name: Current video name
            - video_index: Index of current video
            - total_videos: Total number of videos
            - frame: Current frame
            - total_frames: Total frames in current video
            - fps: Processing speed (frames per second)
            - eta: Estimated time remaining in seconds
            - eta_finish_time: Estimated finish time timestamp
            - overall_progress: Overall progress as percentage (0-100)

        """
        # Handle different input formats for videos parameter
        if not isinstance(videos, dict):
            # Convert single path or list of paths to proper format
            from napari_pyav._reader import FastVideoReader

            from octron.sam_octron.helpers.video_loader import probe_video

            # Ensure it's a list
            if isinstance(videos, (str, Path)):
                video_paths = [Path(videos)]
            else:
                video_paths = [Path(p) for p in videos]

            # Build the videos_dict (internal format) from paths
            videos_dict = {}
            for video_path in video_paths:
                video_dict = probe_video(video_path, verbose=False)
                video_dict["video"] = FastVideoReader(
                    video_path, read_format="rgb24"
                )
                videos_dict[video_dict["video_name"]] = video_dict
        else:
            # Already in dict format (GUI usage)
            videos_dict = videos

        # Resolve Boxmot tracker configuration
        # Priority: tracker_cfg_path (custom YAML) > tracker_name
        # (name-based lookup)
        if tracker_cfg_path is not None:
            # User supplied a custom tracker config YAML directly
            tracker_cfg_path = Path(tracker_cfg_path)
            if not tracker_cfg_path.exists():
                raise FileNotFoundError(
                    f"Tracker config YAML not found: {tracker_cfg_path}"
                )
            tracker_config = load_boxmot_tracker_config(tracker_cfg_path)
            # Extract tracker_id from the top-level key of the config YAML
            tracker_id = next(iter(tracker_config))
            logger.info(
                f"Using custom tracker config: {tracker_cfg_path} "
                f"(tracker: {tracker_id})"
            )
        elif tracker_name is not None:
            # Resolve tracker name via flexible lookup in boxmot_trackers.yaml
            trackers_yaml_path = (
                octron_base_path / "tracking/boxmot_trackers.yaml"
            )
            trackers_dict = load_boxmot_trackers(trackers_yaml_path)
            tracker_id, tracker_info = resolve_tracker(
                tracker_name, trackers_dict
            )
            tracker_cfg_path = octron_base_path / tracker_info["config_path"]
            tracker_config = load_boxmot_tracker_config(tracker_cfg_path)
            logger.info(f"Resolved tracker '{tracker_name}' -> {tracker_id}")
        else:
            raise ValueError(
                "Either 'tracker_name' or 'tracker_cfg_path' must be "
                "provided. Use tracker_name for name-based lookup "
                "(e.g. 'ByteTrack') or tracker_cfg_path for a custom "
                "tracker config YAML."
            )

        if not tracker_config:
            raise ValueError(
                f"Tracker config could not be loaded for tracker {tracker_id}"
            )

        # Apply user-provided parameter overrides (tracker_params)
        if tracker_params:
            config_parameters = tracker_config[tracker_id].get(
                "parameters", {}
            )
            for param_name, param_value in tracker_params.items():
                if param_name in config_parameters:
                    tracker_config[tracker_id]["parameters"][param_name][
                        "current_value"
                    ] = param_value
                    logger.debug(
                        f"Tracker param override: {param_name} = {param_value}"
                    )
                else:
                    logger.warning(
                        f"Unknown tracker parameter '{param_name}' — ignored. "
                        f"Available: {list(config_parameters.keys())}"
                    )

        # Validate the model path
        model_path = Path(model_path)
        assert model_path.exists(), f"Model path {model_path} does not exist."

        # Determine model task (detect vs segment). Read the checkpoint
        # metadata once and reuse it for the per-video model load below,
        # so the loader class (YOLO vs RTDETR) is chosen without
        # re-reading the checkpoint each iteration.
        model_meta = self.get_model_info(model_path)
        model_task = model_meta.get("task") or "segment"
        is_segment = model_task == "segment"
        logger.info(
            f"Model task: {model_task} "
            f"({'segmentation' if is_segment else 'detection'})"
        )

        # Detection models do not produce masks — disable
        # mask-dependent options
        region_details = bool(region_properties) or bool(extra_properties)
        if not is_segment:
            region_properties = None
            extra_properties = None
            region_details = False
            opening_radius = 0

        # Try to find model args
        model_args = self.load_model_args(model_name_path=model_path)
        if model_args is not None:
            logger.info(
                f"Model args loaded from {model_path.parent.parent.as_posix()}"
            )
            imgsz = model_args["imgsz"]
            rect = model_args.get("rect", True)
            logger.info(f"Image size: {imgsz}, rect={rect}")
        else:
            logger.info(
                "No model args found, using default image size of "
                "640 and rect=True"
            )
            imgsz = 640
            rect = True

        skip_frames = int(max(0, skip_frames))

        if one_object_per_label:
            logger.warning("Tracking only one object per label.")

        # Calculate total frames across all videos
        total_videos = len(videos_dict)
        # Create dictionary of frame iterators, considering skip_frames
        for video_name, video_dict in videos_dict.items():
            num_frames_total_video = video_dict["num_frames"]
            frame_iterator = range(0, num_frames_total_video, skip_frames + 1)
            videos_dict[video_name]["frame_iterator"] = frame_iterator
            videos_dict[video_name]["num_frames_analyzed"] = len(
                frame_iterator
            )

        total_frames = sum(
            v["num_frames_analyzed"] for v in videos_dict.values()
        )

        # Resolve the optional local prediction cache (explicit opt-in only).
        # Precedence: local_cache_dir argument > config.yaml
        # prediction_cache_dir > off.
        # When enabled, each video's output is written under
        # <cache>/octron_cache_<pid> and moved to its final destination on
        # completion (avoids zarr atomic-write failures on SMB/network shares).
        import atexit

        from octron import config as _octron_config
        from octron.analysis_octron.helpers.cache_io import (
            is_network_path,
            move_prediction_folder,
        )

        _cache_base = (
            Path(local_cache_dir)
            if local_cache_dir is not None
            else _octron_config.get_prediction_cache_dir()
        )
        _cache_root = None
        if _cache_base is not None:
            _cache_root = Path(_cache_base) / f"octron_cache_{os.getpid()}"
            _cache_root.mkdir(parents=True, exist_ok=True)
            atexit.register(
                lambda p=_cache_root: shutil.rmtree(p, ignore_errors=True)
            )
            logger.info(f"Local prediction cache: {_cache_root}")
        elif output_dir is not None and is_network_path(output_dir):
            logger.warning(
                f"Writing predictions to a network share ({output_dir}). For "
                f"reliability/speed, set a local cache dir in config.yaml "
                f"(prediction_cache_dir) or pass local_cache_dir."
            )

        # Process each video
        for video_index, (video_name, video_dict) in enumerate(
            videos_dict.items(), start=0
        ):
            num_frames = video_dict["num_frames_analyzed"]

            logger.info(
                f"Processing video {video_index + 1}/{total_videos}: "
                f"{video_name}"
            )
            video_path = Path(video_dict["video_file_path"])

            # Check overwrite BEFORE loading the model to avoid
            # unnecessary work.
            # The overwrite/skip check is always on the FINAL destination.
            _pred_root = Path(output_dir) if output_dir else video_path.parent
            final_save_dir = (
                _pred_root
                / "octron_predictions"
                / f"{video_path.stem}_{tracker_name}"
            )
            if final_save_dir.exists() and overwrite:
                shutil.rmtree(final_save_dir)
            elif final_save_dir.exists() and not overwrite:
                logger.info(
                    f"Skipping {video_name}: predictions already "
                    f"exist at {final_save_dir}. Pass --overwrite "
                    f"to replace."
                )
                yield {
                    "stage": "skipped_video",
                    "video_name": video_name,
                    "video_index": video_index,
                    "total_videos": total_videos,
                    "save_dir": final_save_dir,
                }
                continue

            # Where output is actually written: the local cache (if configured)
            # or the final destination directly.
            if _cache_root is not None:
                save_dir = (
                    _cache_root
                    / "octron_predictions"
                    / f"{video_path.stem}_{tracker_name}"
                )
                if save_dir.exists():
                    shutil.rmtree(
                        save_dir
                    )  # clear stale cache from a prior run
            else:
                save_dir = final_save_dir

            # Load model anew for every video since the tracker persists
            try:
                model = self.load_model(
                    model_name_path=model_path, model_info=model_meta
                )
                if not model:
                    logger.error(f"Failed to load model from {model_path}")
                    return
            except Exception as e:
                logger.error(f"Error during initialization: {e}")
                return

            # DEPRECATED
            # if max(video_dict['height'], video_dict['width']) < imgsz:
            #     print(f"⚠ Video resolution is smaller than the model
            #     image size ({imgsz}). Setting retina_masks to False.")
            #     retina_masks = False
            # else:
            #     retina_masks = True
            retina_masks = bool(is_segment)

            save_dir.mkdir(parents=True, exist_ok=True)

            # Set up boxmot tracker
            # Encourage garbage collection of any old tracker objects
            gc.collect()
            is_reid = tracker_config[tracker_id]["is_reid"]
            tracker_parameters = tracker_config[tracker_id]["parameters"]
            # Transcribe tracker_parameters - only take "current_value"
            custom_tracker_params = {}
            for param_name, param_config in tracker_parameters.items():
                assert "current_value" in param_config
                custom_tracker_params[param_name] = param_config[
                    "current_value"
                ]
            custom_tracker_params["nr_classes"] = len(model.names)
            per_class = custom_tracker_params.get("per_class", False)
            # Initialize tracker with the custom parameters.
            # Resolve ReID weights into the OCTRON model cache
            # (config.py) so a bare filename like
            # 'osnet_x1_0_market1501.pt' is downloaded next to the
            # YOLO/SAM models.
            reid_weights = None
            if is_reid:
                reid_model = Path(tracker_config[tracker_id]["reid_model"])
                if reid_model.parent == Path("."):
                    reid_weights = (
                        _octron_config.get_reid_weights_dir() / reid_model.name
                    )
                else:
                    reid_weights = reid_model
            tracker = create_tracker(
                tracker_type=tracker_config[tracker_id]["tracker_type"],
                reid_weights=reid_weights,
                device=device,
                per_class=per_class,
                evolve_param_dict=custom_tracker_params,
            )
            # Reset any internal state the tracker might have
            # September 2025: This is currently not handled
            # consistently across BoxMot trackers
            # TODO: Follow up on this
            if hasattr(tracker, "reset"):
                tracker.reset()  # Call reset if available
            elif hasattr(tracker, "tracker") and hasattr(
                tracker.tracker, "reset"
            ):
                tracker.tracker.reset()
            if hasattr(tracker, "tracks"):
                tracker.tracks = []

            # Prepare prediction stores (segmentation only —
            # detection has no masks)
            prediction_store = None
            if is_segment:
                prediction_store_dir = save_dir / "predictions.zarr"
                prediction_store = create_prediction_store(
                    prediction_store_dir
                )

            # Process video frames
            video = video_dict["video"]
            tracking_df_dict = {}
            track_id_label_dict = {}
            # Standard (multi-object) tracking maps each
            # (boxmot track ID, label) pair to a stable OCTRON track ID
            # (see the else-branch below), so a boxmot ID that is matched
            # to different classes over time is split into separate,
            # label-consistent tracklets instead of raising.
            split_track_ids = {}
            next_split_track_id = 1
            video_prediction_start = time.time()
            frame_start = time.time()
            all_ids = []

            # Initialize buffer structures for masks (segmentation only)
            mask_buffers = {}  # track_id -> {frame_idx: mask}
            buffer_counts = {}  # track_id -> count
            mask_stores = {}  # track_id -> zarr array

            # B023: the closure reads the buffer dicts of the current
            # video-loop iteration only and is never called after the
            # iteration ends, so late binding is safe here.
            def _flush_mask_buffer(track_id):
                """Flush a track's mask buffer to disk."""
                if (
                    track_id not in buffer_counts  # noqa: B023
                    or buffer_counts[track_id] == 0  # noqa: B023
                ):
                    return

                # Get the buffer and store
                mask_buffer = mask_buffers[track_id]  # noqa: B023
                mask_store = mask_stores[track_id]  # noqa: B023
                frame_indices = sorted(mask_buffer.keys())
                stacked_masks = np.stack(
                    [mask_buffer[idx] for idx in frame_indices]
                )
                mask_store[frame_indices, :, :] = stacked_masks
                mark_frames_annotated(mask_store, frame_indices)

                # Clear buffer
                mask_buffers[track_id].clear()  # noqa: B023
                buffer_counts[track_id] = 0  # noqa: B023
                logger.debug(
                    f"Saved mask buffer for track {track_id} to zarr "
                    f"({len(frame_indices)} frames)"
                )

            for frame_no, frame_idx in enumerate(
                video_dict["frame_iterator"], start=0
            ):
                try:
                    frame = video[frame_idx]

                except StopIteration:
                    logger.warning(
                        f"Could not read frame {frame_idx} from "
                        f"video {video_name}"
                    )
                    continue

                # Before processing the results, yield progress
                # information. This is because we want this
                # information regardless of whether there were any
                # detections in the frame
                # Update timing information
                frame_time = time.time() - frame_start if frame_no > 0 else 0
                yield {
                    "stage": "processing",
                    "video_name": video_name,
                    "video_index": video_index,
                    "total_videos": total_videos,
                    "frame": frame_no + 1,
                    "total_frames": num_frames,
                    "frame_time": frame_time,
                }
                frame_start = time.time()
                # Run tracking on this frame
                results = model.predict(
                    source=frame,
                    task=model_task,
                    project=save_dir.parent.as_posix(),
                    name=save_dir.name,
                    show=False,
                    rect=rect,
                    save=False,
                    verbose=False,
                    imgsz=imgsz,
                    max_det=2000,
                    conf=conf_thresh,
                    iou=iou_thresh,
                    device=device,
                    # original image resolution, not inference resolution
                    retina_masks=retina_masks,
                    save_txt=False,
                    save_conf=False,
                )
                # Then process the results ...
                try:
                    confidences = results[0].boxes.conf.cpu().numpy()
                    classes = results[0].boxes.cls.cpu().numpy()
                    label_names = tuple(
                        [
                            results[0].names[int(r)]
                            for r in results[0].boxes.cls.cpu().numpy()
                        ]
                    )
                    boxes = results[0].boxes.xyxy.cpu().numpy()
                    if is_segment:
                        masks = results[0].masks.data.cpu().numpy()
                    else:
                        masks = None
                except AttributeError as e:
                    logger.debug(f"No result for frame_idx {frame_idx}: {e}")
                    continue

                # Pass things to the boxmot tracker
                # INPUT:  M X (x, y, x, y, conf, cls)
                tracker_input = np.hstack(
                    [
                        boxes,
                        confidences[:, np.newaxis],
                        classes[:, np.newaxis],
                    ]
                )
                try:
                    tracking_result = tracker.update(tracker_input, frame)
                except Exception as e:
                    # opt(exception=True) logs the full traceback (not just
                    # str(e)), which is needed to pin down exactly which
                    # line inside the tracker raised -- e.g. numpy version
                    # differences around float()/int() on non-0d arrays.
                    logger.opt(exception=True).warning(
                        f"Tracker error on frame {frame_idx}: {e}"
                    )
                    continue
                if tracking_result.shape[0] == 0:
                    logger.debug(
                        f"No tracking result found for frame_idx {frame_idx}"
                    )
                    continue

                # Map tracking results to original detections
                tracked_ids, tracked_idxs = self.map_detection_index(
                    tracker_input,
                    tracking_result,
                    per_class=per_class,
                    verbose=False,
                )
                # Skip if no valid tracks found
                if not tracked_idxs:
                    logger.debug(
                        f"No valid tracks mapped for frame_idx {frame_idx}"
                    )
                    continue

                # Filter all result arrays using tracked_box_indices
                tracked_confidences = confidences[tracked_idxs]
                tracked_label_names = [label_names[i] for i in tracked_idxs]
                tracked_boxes = boxes[tracked_idxs]
                tracked_masks = (
                    masks[tracked_idxs]
                    if is_segment
                    else [None] * len(tracked_idxs)
                )

                # Extract tracks
                for track_id, label, conf, bbox, mask in zip(
                    tracked_ids,
                    tracked_label_names,
                    tracked_confidences,
                    tracked_boxes,
                    tracked_masks,
                    strict=False,
                ):
                    # Figure out if you can use the track_id or
                    # whether it needs to be replaced - this is a
                    # special case for when "1 subject"
                    # (one_object_per_label) is active

                    if one_object_per_label or iou_thresh < 0.01:
                        # ! Use 'label' as keys in track_id_label_dict
                        # There is only one object/track ID per label
                        if label in track_id_label_dict:
                            # Overwrite whatever current track ID is
                            # assigned to this label
                            track_id = track_id_label_dict[label]
                        else:
                            # Assign a new, custom track ID
                            current_ids = list(track_id_label_dict.values())
                            track_id = (
                                (max(current_ids) + 1) if current_ids else 1
                            )
                            track_id_label_dict[label] = track_id
                    else:
                        # There can be multiple objects/track IDs per
                        # label. A boxmot track ID can be matched to
                        # detections of different classes over its
                        # lifetime: boxmot associates class-agnostically
                        # and overwrites a track's class on every match,
                        # only preserving class identity when
                        # per_class=True (which several trackers, incl.
                        # BoostTrack, do not support). Map each
                        # (boxmot track ID, label) pair to a stable
                        # OCTRON track ID so a mid-track class change
                        # becomes a separate, label-consistent tracklet
                        # instead of raising.
                        pair_key = (track_id, label)
                        if pair_key not in split_track_ids:
                            split_track_ids[pair_key] = next_split_track_id
                            next_split_track_id += 1
                        track_id = split_track_ids[pair_key]

                    # Take care of zarr array and tracking dataframe
                    if track_id not in all_ids:
                        # Initialize mask store (only for segmentation models)
                        if is_segment:
                            video_shape = (
                                video_dict["num_frames"],
                                video_dict["height"],
                                video_dict["width"],
                            )
                            mask_store = create_prediction_zarr(
                                prediction_store,
                                f"{track_id}_masks",
                                shape=video_shape,
                                # 1 frame/chunk: napari reads one
                                # frame per seek.
                                chunk_size=1,
                                fill_value=-1,
                                dtype="int8",
                                video_hash="",
                            )
                            mask_store.attrs["label"] = label
                            mask_store.attrs["classes"] = results[0].names
                            mask_buffers[track_id] = {}
                            buffer_counts[track_id] = 0
                            mask_stores[track_id] = mask_store

                        # Initialize tracking dataframe
                        tracking_df = self.create_tracking_dataframe(
                            video_dict,
                            region_properties=region_properties,
                            extra_properties=extra_properties,
                        )
                        tracking_df.attrs["video_name"] = video_name
                        tracking_df.attrs["label"] = label
                        tracking_df.attrs["track_id"] = track_id
                        tracking_df_dict[track_id] = tracking_df

                        all_ids.append(track_id)
                    else:
                        tracking_df = tracking_df_dict[track_id]
                        assert tracking_df.attrs["track_id"] == track_id, (
                            "ID mismatch"
                        )
                        assert tracking_df.attrs["label"] == label, (
                            "Label mismatch"
                        )
                        if is_segment:
                            mask_store = mask_stores[track_id]

                    # Check if a row already exists and compare
                    # current confidence with existing one
                    # This happens if one_object_per_label is True or
                    # iou_thresh < 0.01 and there are multiple
                    # detections
                    if (frame_no, frame_idx, track_id) in tracking_df.index:
                        existing_conf = tracking_df.loc[
                            (frame_no, frame_idx, track_id), "confidence"
                        ]
                        if conf <= existing_conf and iou_thresh >= 0.01:
                            # Skip this detection if a better one
                            # already exists and we are not fusing
                            # masks (iou_thresh > 0)
                            continue
                        else:
                            # Average the confidence values
                            conf = (conf + existing_conf) / 2

                    # Mask processing (segmentation models only)
                    if is_segment:
                        mask = postprocess_mask(
                            mask, opening_radius=opening_radius
                        )
                        if iou_thresh < 0.01:
                            # Fuse this mask with prior mask (if any)
                            # from buffer or zarr
                            if frame_idx in mask_buffers[track_id]:
                                previous_mask = mask_buffers[track_id][
                                    frame_idx
                                ].copy()
                            else:
                                previous_mask = mask_store[
                                    frame_idx, :, :
                                ].copy()
                                previous_mask[previous_mask == -1] = 0
                            mask = np.logical_or(previous_mask, mask)
                            mask = mask.astype("int8")
                        # Add to buffer instead of writing directly
                        mask_buffers[track_id][frame_idx] = mask
                        buffer_counts[track_id] = (
                            buffer_counts.get(track_id, 0) + 1
                        )
                        if buffer_counts[track_id] >= buffer_size:
                            _flush_mask_buffer(track_id)

                    # Store tracking data directly (no buffering for
                    # tracking dataframes)
                    tracking_df.loc[
                        (frame_no, frame_idx, track_id), "pos_x"
                    ] = (bbox[0] + bbox[2]) / 2
                    tracking_df.loc[
                        (frame_no, frame_idx, track_id), "pos_y"
                    ] = (bbox[1] + bbox[3]) / 2
                    bbox_w = bbox[2] - bbox[0]
                    bbox_h = bbox[3] - bbox[1]
                    tracking_df.loc[
                        (frame_no, frame_idx, track_id), "bbox_area"
                    ] = bbox_w * bbox_h
                    tracking_df.loc[
                        (frame_no, frame_idx, track_id), "bbox_aspect_ratio"
                    ] = bbox_w / bbox_h if bbox_h > 0 else np.nan
                    tracking_df.loc[
                        (frame_no, frame_idx, track_id), "bbox_x_min"
                    ] = bbox[0]
                    tracking_df.loc[
                        (frame_no, frame_idx, track_id), "bbox_x_max"
                    ] = bbox[2]
                    tracking_df.loc[
                        (frame_no, frame_idx, track_id), "bbox_y_min"
                    ] = bbox[1]
                    tracking_df.loc[
                        (frame_no, frame_idx, track_id), "bbox_y_max"
                    ] = bbox[3]
                    tracking_df.loc[
                        (frame_no, frame_idx, track_id), "confidence"
                    ] = conf

                    # If region_properties or extra_properties are
                    # specified, supplement info from regionprops
                    # extraction (only available for segmentation
                    # models with masks)
                    regions_props = None
                    if region_details and is_segment:
                        _, regions_props = find_objects_in_mask(
                            mask,
                            min_area=0,
                            properties=region_properties,
                            intensity_image=frame,
                            extra_properties=extra_properties,
                        )
                        if not regions_props:
                            # Skip if no regions were found
                            continue

                        # Collect property keys (expanded names from
                        # regionprops_table)
                        _skip = {"label", "centroid"}
                        all_prop_keys = [
                            k for k in regions_props[0] if k not in _skip
                        ]

                        if len(regions_props) == 1:
                            # Single region — store scalars directly
                            region = regions_props[0]
                            centroid = region["centroid"]
                            tracking_df.loc[
                                (frame_no, frame_idx, track_id), "pos_x"
                            ] = centroid[1]
                            tracking_df.loc[
                                (frame_no, frame_idx, track_id), "pos_y"
                            ] = centroid[0]
                            for k in all_prop_keys:
                                tracking_df.loc[
                                    (frame_no, frame_idx, track_id), k
                                ] = region[k]
                        else:
                            # Multiple disconnected regions in one
                            # detection mask.
                            # Store a tuple of per-region values as a
                            # string so no information is lost.
                            # Stored as e.g. "(120.5, 85.3)".
                            # This avoids pandas dtype conflicts
                            # (float columns cannot hold tuple
                            # objects) and is parsed back by
                            # _resolve_tuples() during results loading.
                            idx = (frame_no, frame_idx, track_id)
                            centroids = [r["centroid"] for r in regions_props]
                            tracking_df.loc[idx, "pos_x"] = str(
                                tuple(float(c[1]) for c in centroids)
                            )
                            tracking_df.loc[idx, "pos_y"] = str(
                                tuple(float(c[0]) for c in centroids)
                            )
                            for k in all_prop_keys:
                                tracking_df.loc[idx, k] = str(
                                    tuple(float(r[k]) for r in regions_props)
                                )

                # A FRAME IS COMPLETE

            # A VIDEO IS COMPLETE
            if is_segment:
                for track_id in all_ids:
                    _flush_mask_buffer(track_id)

            # Save each tracking DataFrame with a label column added
            for track_id, tr_df in tracking_df_dict.items():
                label = tr_df.attrs["label"]
                df_to_save = tr_df.copy()
                # Add the label column (will be filled with the same
                # value for all rows)
                df_to_save.insert(0, "label", label)

                # Save to CSV with metadata header
                filename = f"{label}_track_{track_id}.csv"
                csv_path = save_dir / filename

                # Create header with metadata
                header = [
                    f"video_name: {tr_df.attrs.get('video_name', 'unknown')}",
                    f"frame_count: {tr_df.attrs.get('frame_count', '')}",
                    f"frame_count_analyzed: "
                    f"{tr_df.attrs.get('frame_count_analyzed', '')}",
                    f"video_height: {tr_df.attrs.get('video_height', '')}",
                    f"video_width: {tr_df.attrs.get('video_width', '')}",
                    f"created_at: "
                    f"{tr_df.attrs.get('created_at', str(datetime.now()))}",
                    "",  # Empty line for separation
                ]

                # Write the header and then the data
                with open(csv_path, "w") as f:
                    f.write("\n".join(header) + "\n")
                    df_to_save.to_csv(f, na_rep="NaN", lineterminator="\n")
                logger.debug(
                    f"Saved tracking data for '{label}' "
                    f"(track ID: {track_id}) to {filename}"
                )

            # Save a json file with all metadata / parameters used
            # for prediction
            json_meta_path = save_dir / "prediction_metadata.json"

            # Prepare model_path for metadata: try to make it
            # relative if project_path is set
            meta_model_path_str = model_path.as_posix()
            if self.project_path:
                # ValueError happens if model_path is not under project_path
                with contextlib.suppress(ValueError):
                    meta_model_path_str = Path(
                        os.path.relpath(model_path, self.project_path)
                    ).as_posix()

            # Before saving metadata, get rid of some unnecessary fields
            if model_args is not None:
                for key in [
                    "project_path",
                    "name",
                    "mode",
                    "project",
                    "model",
                    "data",
                    "disk",
                    "show",
                    "save_frames",
                    "save_txt",
                    "save_conf",
                    "save_crop",
                    "show_labels",
                    "show_conf",
                    "show_boxes",
                    "line_width",
                    "workers",
                    "cache",
                    "save_dir",
                ]:
                    model_args.pop(key, None)

            if "reid_weights" in custom_tracker_params:
                _ = custom_tracker_params.pop(
                    "reid_weights"
                )  # This info exists twice

            metadata_to_save = {
                "octron_version": octron_version,
                "prediction_start_timestamp": datetime.fromtimestamp(
                    video_prediction_start
                ).isoformat(),
                "prediction_end_timestamp": datetime.now().isoformat(),
                "model_classes": {str(k): v for k, v in model.names.items()},
                "video_info": {
                    "original_video_name": video_name,
                    "original_video_path": video_dict["video_file_path"],
                    "num_frames_original": video_dict["num_frames"],
                    "num_frames_analyzed": video_dict["num_frames_analyzed"],
                    "height": video_dict["height"],
                    "width": video_dict["width"],
                    "fps_original": video_dict.get("fps", "unknown"),
                    # FastVideoReader uses read_format='rgb24';
                    # intensity columns -0, -1, -2 map to R, G, B
                    "channel_order": "rgb",
                },
                "prediction_parameters": {
                    "model_path": meta_model_path_str,
                    "model_task": model_task,
                    "model_imgsz": imgsz,
                    "model_retina_masks": retina_masks,
                    "region_properties": list(region_properties)
                    if region_properties
                    else None,
                    "extra_properties": [
                        fn.__name__ for fn in extra_properties
                    ]
                    if extra_properties
                    else None,
                    "device": device,
                    "tracker_name": tracker_name,
                    "skip_frames": skip_frames,
                    "one_object_per_label": one_object_per_label,
                    "iou_thresh": iou_thresh,
                    "conf_thresh": conf_thresh,
                    "opening_radius": opening_radius,
                    "overwrite_existing_predictions": overwrite,
                },
                "tracker_configuration": {
                    "tracker_type": tracker_config[tracker_id]["tracker_type"],
                    "is_reid": is_reid,
                    "reid_model": tracker_config[tracker_id]["reid_model"]
                    if is_reid
                    else None,
                    # All parameters from evolve_param_dict
                    "parameters": custom_tracker_params,
                },
                "original_model_training_args": model_args
                if model_args is not None
                else "Model args not found",
            }

            with open(json_meta_path, "w") as f:
                json.dump(metadata_to_save, f, indent=4)
            logger.info(
                f"Saved prediction metadata to {json_meta_path.as_posix()}"
            )

            # When caching, close the zarr stores and move the completed video
            # folder to its final destination before reporting it, so consumers
            # (e.g. the GUI) load results from the final location.
            reported_save_dir = save_dir
            if _cache_root is not None:
                if is_segment and prediction_store is not None:
                    with contextlib.suppress(Exception):
                        prediction_store.close()
                mask_stores.clear()
                prediction_store = None
                gc.collect()
                move_prediction_folder(save_dir, final_save_dir)
                reported_save_dir = final_save_dir

            yield {
                "stage": "video_complete",
                "video_name": video_name,
                "save_dir": reported_save_dir,
            }

        # Clean up the local cache root (each completed video was already moved
        # to its final destination at its video_complete).
        if _cache_root is not None and _cache_root.exists():
            shutil.rmtree(_cache_root, ignore_errors=True)

        # ALL COMPLETE
        yield {
            "stage": "complete",
            "total_videos": total_videos,
            "total_frames": total_frames,
        }

    def create_tracking_dataframe(
        self,
        video_dict,
        region_properties=None,
        extra_properties=None,
    ):
        """Create an empty DataFrame for tracking data and metadata.

        Uses the video_dict to get number of frames that are expected
        for the tracking dataframe and to store the video metadata in
        the DataFrame attributes.

        Parameters
        ----------
        video_dict : dict
            Dictionary with video metadata including num_frames
        region_properties : list or tuple, optional
            Region-property columns are added dynamically during
            prediction (not pre-created), because regionprops_table
            may expand one property into several columns:
            Ontensity-based functions expand to one column per image
            channel (e.g. <name>-0/-1/-2 for RGB).
        extra_properties : tuple of callables, optional
            Custom-function columns. Intensity-based functions expand to
            one column per image channel (e.g. <name>-0/-1/-2 for RGB).

        Returns
        -------
        pd.DataFrame
            Empty DataFrame initialized for tracking data

        """
        import pandas as pd

        assert "num_frames_analyzed" in video_dict, (
            "Video metadata must include 'num_frames_analyzed'"
        )
        # Create a flat column structure — base columns are always present
        columns = [
            "confidence",
            "pos_x",
            "pos_y",
            "bbox_area",
            "bbox_aspect_ratio",
            "bbox_x_min",
            "bbox_x_max",
            "bbox_y_min",
            "bbox_y_max",
        ]
        # Region-property AND extra-property columns are NOT pre-created here.
        # regionprops_table may expand a single property into multiple columns
        # (e.g. intensity_mean -> intensity_mean-0, -1, -2 for RGB;
        #        moments_hu    -> moments_hu-0 .. moments_hu-6).
        # The same applies to intensity-based extra_properties (custom
        # functions): with a multichannel (RGB) intensity image
        # skimage calls them once per channel and writes
        # <name>-0/-1/-2, so pre-creating a bare <name> column would
        # leave it permanently NaN. All region/extra-property columns
        # are therefore discovered at runtime from the regionprops
        # output and added to the DataFrame dynamically via .loc (see
        # predict_batch). The region_properties / extra_properties
        # args are accepted only for API symmetry.

        # Initialize the DataFrame with NaN values
        df = pd.DataFrame(
            index=pd.MultiIndex.from_product(
                [
                    list(range(video_dict["num_frames_analyzed"])),
                    # Empty frame_idx list - will be populated
                    # during tracking
                    [],
                    # Empty track_id list - will be populated
                    # during tracking
                    [],
                ],
                names=["frame_counter", "frame_idx", "track_id"],
            ),
            columns=columns,
        )
        # Add metadata as DataFrame attributes
        df.attrs = {
            "video_hash": video_dict.get("hash", ""),
            "video_name": None,  # Will be filled in later
            "video_height": video_dict.get("height", np.nan),
            "video_width": video_dict.get("width", np.nan),
            "frame_count": video_dict["num_frames"],
            "frame_count_analyzed": video_dict["num_frames_analyzed"],
            "created_at": str(datetime.now()),
        }

        return df

    def load_predictions(
        self,
        save_dir,
        sigma_tracking_pos=0,
        open_viewer=True,
        show_cleaner_widget=True,
        viewer=None,
    ):
        """Load the predictions in an OCTRON output directory.

        Optionally displays them in a new napari viewer.

        Track positions are shown raw (no interpolation, no smoothing)
        by default, so the viewer always reflects the actual recorded
        data -- this matters for the prediction cleaner's join review,
        where silently gap-filled or smoothed positions could mislead
        a fuse/delete decision. Pass ``sigma_tracking_pos`` explicitly
        for a smoother-looking (but no longer raw) display.

        Parameters
        ----------
        save_dir : str or Path
            Path to the directory with the predictions
        sigma_tracking_pos : int
            Sigma for Gaussian smoothing of tracking positions. 0 (the
            default) disables smoothing.
        open_viewer : bool
            Whether to open the napari viewer or not
        show_cleaner_widget : bool
            Whether to auto-dock the prediction cleaner widget onto the
            viewer (only relevant when open_viewer=True). Currently a UI
            shell only (no track-fusion logic wired up yet). Default True.
        viewer : napari.viewer.Viewer, optional
            Reuse this existing viewer instead of creating a new one
            (only relevant when open_viewer=True). The caller is
            responsible for clearing its layers first if a clean reload
            is desired — used by the prediction cleaner widget to refresh
            in place after a fuse/revert/reset operation without opening
            an extra window. None (default) creates a new viewer.


        Yields
        ------
        6 objects in total
        label : str
            Label of the object
        track_id : int
            Track ID of the object
        color : array-like
            RGBA color of the object (range 0-1)
        tracking_data : pd.DataFrame
            DataFrame with tracking data for the object
        features_data : pd.DataFrame
            DataFrame with features data for the object
        masks : zarr.Array
            Zarr array with masks for the object


        """
        save_dir = Path(save_dir)
        analysis_results = AnalysisResults(save_dir)
        track_id_label = analysis_results.track_id_label
        assert track_id_label is not None, (
            "No track ID - label mapping found in the results"
        )
        if not track_id_label:
            # No prediction results for this video (e.g. zero
            # detections/tracks). Nothing to load — warn and bail out
            # before touching any further per-track files (tracking
            # CSVs, mask zarr), which would otherwise raise.
            logger.warning(
                f"No prediction results found in '{save_dir.name}' — "
                f"nothing to load (were any objects detected/tracked "
                f"in this video?)."
            )
            return
        has_masks = analysis_results.has_masks
        tracking_data = analysis_results.get_tracking_data(
            interpolate=False,
            sigma=sigma_tracking_pos,
        )
        mask_data = analysis_results.get_mask_data() if has_masks else {}

        if open_viewer:
            if viewer is None:
                from octron import _suppress_known_dependency_warnings

                with _suppress_known_dependency_warnings():
                    viewer = napari.Viewer()
            if (
                analysis_results.video is not None
                and analysis_results.video_dict is not None
            ):
                add_layer = viewer.add_image
                layer_dict = {
                    "name": analysis_results.video_dict["video_name"],
                    "metadata": analysis_results.video_dict,
                }
                add_layer(analysis_results.video, **layer_dict)
            elif (
                analysis_results.height is not None
                and analysis_results.width is not None
            ):
                add_layer = viewer.add_image
                layer_dict = {"name": "dummy mask"}
                add_layer(
                    np.zeros(
                        (analysis_results.height, analysis_results.width)
                    ),
                    **layer_dict,
                )
            else:
                if not has_masks:
                    logger.warning(
                        "Detection results — no video or mask "
                        "dimensions available for viewer background."
                    )
                else:
                    raise ValueError(
                        "Could not load video or mask metadata for viewer"
                    )

            if show_cleaner_widget:
                # Prediction cleaner: merges over-segmented tracks/masks
                # into coherent timelines. Auto-docked here since this is
                # exactly the point where a prediction folder's results
                # become visible in napari (reader-triggered or direct
                # notebook/script use). UI shell only for now — no
                # track-fusion logic wired up yet.
                from octron.cleanup_octron.cleanup_widget import (
                    octron_prediction_cleaner_widget,
                )

                viewer.window.add_dock_widget(
                    octron_prediction_cleaner_widget(
                        viewer,
                        analysis_results=analysis_results,
                        save_dir=save_dir,
                    ),
                    name="OCTRON - Prediction cleaner",
                )

        # Collect results per track for ordered layer addition
        results_per_track = []
        for track_id, label in track_id_label.items():
            if track_id not in tracking_data:
                logger.warning(
                    f"No tracking data for track_id {track_id} "
                    f"(label '{label}'), skipping."
                )
                continue
            color, napari_colormap = analysis_results.get_color_for_track_id(
                track_id
            )
            tracking_df = tracking_data[track_id]["data"]
            features_df = tracking_data[track_id]["features"]
            masks = (
                mask_data[track_id]["data"] if track_id in mask_data else None
            )
            results_per_track.append(
                (
                    track_id,
                    label,
                    color,
                    napari_colormap,
                    tracking_df,
                    features_df,
                    masks,
                )
            )

        if open_viewer:
            # Add mask layers first (bottom)
            for (
                track_id,
                label,
                _color,
                napari_colormap,
                _tracking_df,
                _features_df,
                masks,
            ) in results_per_track:
                if masks is not None:
                    viewer.add_labels(
                        masks,
                        name=f"{label} - MASKS - id {track_id}",
                        opacity=0.5,
                        blending="translucent",
                        colormap=napari_colormap,
                        visible=True,
                    )
            # Add track layers second (on top)
            for (
                track_id,
                label,
                _color,
                _napari_colormap,
                tracking_df,
                features_df,
                _masks,
            ) in results_per_track:
                viewer.add_tracks(
                    tracking_df.values,
                    features=features_df.to_dict(orient="list"),
                    blending="translucent",
                    name=f"{label} - id {track_id}",
                    colormap="hsv",
                )
                viewer.layers[f"{label} - id {track_id}"].tail_width = 3
                viewer.layers[f"{label} - id {track_id}"].tail_length = min(
                    analysis_results.num_frames, 250
                )
                viewer.layers[
                    f"{label} - id {track_id}"
                ].color_by = "frame_idx"
            viewer.dims.set_point(0, 0)

        for (
            track_id,
            label,
            color,
            _napari_colormap,
            tracking_df,
            features_df,
            masks,
        ) in results_per_track:
            yield label, track_id, color, tracking_df, features_df, masks
