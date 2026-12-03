import os

from config import (
    DISPLAY_NAMES,
    EXAMPLE_FILES,
    EXAMPLES_DIR,
    SELECTED_BREEDS,
    example_path,
)


def test_one_example_image_per_breed():
    assert list(EXAMPLE_FILES) == SELECTED_BREEDS
    for breed in SELECTED_BREEDS:
        path = example_path(breed)
        assert path == os.path.join(EXAMPLES_DIR, EXAMPLE_FILES[breed])
        assert os.path.isfile(path), path
        assert os.path.getsize(path) > 1000


def test_example_display_names_cover_breeds():
    assert [DISPLAY_NAMES[b] for b in SELECTED_BREEDS] == [
        "Pug",
        "Samoyed",
        "Bombay",
        "Egyptian Mau",
        "Sphynx",
    ]
