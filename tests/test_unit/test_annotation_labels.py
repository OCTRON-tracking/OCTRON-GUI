"""Project-wide annotation vocabulary discovery and dropdown regressions."""

import json
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import pytest

from octron.analysis_octron.helpers.training import collect_project_label_names


def _write_organizer(project, video, entries):
    path = project / video / "object_organizer.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"entries": entries}))
    return path


def _combo_items(combo):
    return [combo.itemText(i) for i in range(combo.count())]


def test_collect_project_label_names_unique_across_videos(tmp_path):
    _write_organizer(
        tmp_path,
        "video_a",
        {
            "0": {
                "label": "mantle",
                "suffix": "1",
                "annotation_layer_metadata": {"type": "Points"},
            },
            "1": {
                "label": "head",
                "annotation_layer_metadata": {"type": "Shapes"},
            },
        },
    )
    _write_organizer(
        tmp_path,
        "video_b",
        {"0": {"label": "head", "suffix": "2"}, "1": {"label": "shrimp"}},
    )

    # No videos or masks exist: discovery must only read the JSON labels.
    assert collect_project_label_names(str(tmp_path)) == [
        "head",
        "mantle",
        "shrimp",
    ]


def test_collect_project_label_names_ignores_invalid_entries(tmp_path):
    _write_organizer(
        tmp_path,
        "video",
        {
            "0": {"label": ""},
            "1": {"label": "   "},
            "2": {"label": None},
            "3": {"label": 42},
            "4": {},
            "5": None,
            "6": {"label": "Head"},
        },
    )
    assert collect_project_label_names(tmp_path) == ["Head"]


@pytest.mark.parametrize("content", ["{", "null", "[]", '{"entries": []}'])
def test_collect_project_label_names_skips_invalid_organizers(
    tmp_path, content
):
    path = _write_organizer(tmp_path, "broken", {})
    path.write_text(content)
    _write_organizer(tmp_path, "valid", {"0": {"label": "head"}})
    assert collect_project_label_names(tmp_path) == ["head"]


def test_collect_project_label_names_ignores_nested_backups(tmp_path):
    _write_organizer(tmp_path, "video", {"0": {"label": "head"}})
    _write_organizer(tmp_path, "video/backup", {"0": {"label": "obsolete"}})
    assert collect_project_label_names(tmp_path) == ["head"]


def test_collect_project_label_names_empty_or_missing_project(tmp_path):
    assert collect_project_label_names(tmp_path) == []
    assert collect_project_label_names(tmp_path / "missing") == []


@pytest.fixture
def widget_stub():
    # Only exercise the real widget methods and dropdown, not model loading
    # or napari viewer construction.
    from qtpy.QtWidgets import QApplication, QComboBox

    from octron.main import octron_widget

    app = QApplication.instance() or QApplication([])
    combo = QComboBox()
    combo.addItems(["Label ...", "\u2295 Create", "\u2296 Remove", "old"])
    layer_type = QComboBox()
    layer_type.addItems(["Layer type ...", "Shapes", "Points"])
    layer_type.setCurrentIndex(2)
    widget = SimpleNamespace(
        video_layer=None,
        label_list_combobox=combo,
        layer_type_combobox=layer_type,
        project_folder_path_label=Mock(),
        project_video_drop_groupbox=Mock(),
        refresh_label_table_list=Mock(),
        analysis_handler=Mock(),
    )
    widget._refresh_annotation_labels = MethodType(
        octron_widget._refresh_annotation_labels, widget
    )
    widget.set_project_folder = MethodType(
        octron_widget.set_project_folder, widget
    )
    yield widget
    # Retain the QApplication for the lifetime of the real combo widgets.
    assert app is not None


def test_project_open_preloads_labels_without_layers_or_type(
    tmp_path, widget_stub
):
    _write_organizer(tmp_path, "a", {"0": {"label": "head"}})
    _write_organizer(
        tmp_path,
        "b",
        {
            "0": {"label": "head"},
            "1": {
                "label": "mantle",
                "annotation_layer_metadata": {"type": "Shapes"},
            },
        },
    )
    changes = []
    widget_stub.label_list_combobox.currentIndexChanged.connect(changes.append)

    widget_stub.set_project_folder(tmp_path)

    assert _combo_items(widget_stub.label_list_combobox) == [
        "Label ...",
        "\u2295 Create",
        "\u2296 Remove",
        "head",
        "mantle",
    ]
    assert widget_stub.label_list_combobox.currentIndex() == 0
    assert widget_stub.layer_type_combobox.currentIndex() == 0
    assert widget_stub.object_organizer.entries == {}
    assert changes == []
    assert not widget_stub.label_list_combobox.signalsBlocked()
    widget_stub.refresh_label_table_list.assert_called_once_with(
        delete_old=True
    )


def test_switching_projects_drops_previous_labels(tmp_path, widget_stub):
    first, second = tmp_path / "first", tmp_path / "second"
    _write_organizer(first, "a", {"0": {"label": "head"}})
    _write_organizer(second, "b", {"0": {"label": "stone"}})
    widget_stub.set_project_folder(first)
    widget_stub.label_list_combobox.addItem("unsaved")

    widget_stub.set_project_folder(second)
    assert _combo_items(widget_stub.label_list_combobox)[3:] == ["stone"]

    empty = tmp_path / "empty"
    empty.mkdir()
    widget_stub.set_project_folder(empty)
    assert widget_stub.label_list_combobox.count() == 3


def test_refresh_keeps_session_names_and_does_not_select_type(
    tmp_path, widget_stub
):
    _write_organizer(tmp_path, "a", {"0": {"label": "head"}})
    widget_stub.set_project_folder(tmp_path)
    widget_stub.label_list_combobox.addItem("unsaved")
    widget_stub.layer_type_combobox.setCurrentIndex(1)
    _write_organizer(tmp_path, "b", {"0": {"label": "mantle"}})

    widget_stub._refresh_annotation_labels()
    widget_stub._refresh_annotation_labels()

    assert _combo_items(widget_stub.label_list_combobox)[3:] == [
        "head",
        "mantle",
        "unsaved",
    ]
    assert widget_stub.layer_type_combobox.currentIndex() == 1


def test_reopening_video_keeps_other_videos_labels(tmp_path, widget_stub):
    from octron.main import octron_widget

    _write_organizer(tmp_path, "a", {"0": {"label": "head"}})
    folder = _write_organizer(
        tmp_path,
        "b",
        {
            "0": {
                "label": "mantle",
                "annotation_layer_metadata": {"type": "Shapes"},
            }
        },
    ).parent
    video = tmp_path / "b.mp4"
    video.touch()
    widget_stub.set_project_folder(tmp_path)
    widget_stub.label_list_combobox.addItem("unsaved")
    widget_stub.label_table_model = SimpleNamespace(
        get_folder_path=Mock(return_value=str(folder)),
        label_dict={str(folder): {"video_file_path": str(video)}},
    )
    for name in (
        "sam_model_list",
        "load_sam_model_btn",
        "predict_next_batch_btn",
        "predict_next_oneframe_btn",
        "hard_reset_layer_btn",
        "sam3detect_thresh",
        "threshold_label",
        "on_mp4_file_dropped_area",
        "create_annotation_layers",
    ):
        setattr(widget_stub, name, Mock())

    octron_widget.on_label_table_double_clicked(widget_stub, Mock())

    assert _combo_items(widget_stub.label_list_combobox)[3:] == [
        "head",
        "mantle",
        "unsaved",
    ]
    widget_stub.create_annotation_layers.assert_called_once()
