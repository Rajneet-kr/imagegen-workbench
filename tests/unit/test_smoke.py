"""Placeholder unit smoke tests for Milestone 0."""

import imagegen


def test_package_importable() -> None:
    """Verify the imagegen package resolves from the src layout."""
    assert hasattr(imagegen, "__file__")
