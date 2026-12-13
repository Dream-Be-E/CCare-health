from dataclasses import dataclass

import pytest

from backend.upload_validation import (
    MAX_IMAGE_BYTES,
    UploadValidationError,
    detected_image_format,
    validate_image_uploads,
)


@dataclass
class FakeUpload:
    name: str
    data: bytes

    def getvalue(self) -> bytes:
        return self.data


def test_detects_supported_image_signatures() -> None:
    assert detected_image_format(b"\x89PNG\r\n\x1a\nrest") == "png"
    assert detected_image_format(b"\xff\xd8\xffrest") == "jpeg"
    assert detected_image_format(b"RIFF1234WEBPrest") == "webp"


def test_rejects_extension_only_payload() -> None:
    with pytest.raises(UploadValidationError, match="不是受支持"):
        validate_image_uploads([FakeUpload("report.png", b"not an image")])


def test_rejects_too_many_or_too_large_images() -> None:
    valid = FakeUpload("report.png", b"\x89PNG\r\n\x1a\nrest")
    with pytest.raises(UploadValidationError, match="最多上传"):
        validate_image_uploads([valid] * 5)
    with pytest.raises(UploadValidationError, match="超过 10 MB"):
        validate_image_uploads(
            [FakeUpload("large.jpg", b"\xff\xd8\xff" + b"0" * MAX_IMAGE_BYTES)]
        )
