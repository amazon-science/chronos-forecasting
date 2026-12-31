# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests
from urllib3.response import HTTPResponse

from chronos import boto_utils


@pytest.fixture
def interrupted_cloudfront(monkeypatch):
    # Deliver one real chunk before requests discovers the advertised body is incomplete.
    response = requests.Response()
    response.status_code = 200
    response.raw = HTTPResponse(
        body=BytesIO(b"part"), headers={"Content-Length": "8"}, preload_content=False, enforce_content_length=True
    )
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: response)
    monkeypatch.setattr(boto_utils, "CHUNK_SIZE", 4)
    monkeypatch.setattr(boto_utils, "MODEL_FILENAMES", ["model.safetensors"])


def test_interrupted_cloudfront_download_retries_from_s3(tmp_path, monkeypatch, interrupted_cloudfront):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    session = Mock()
    session.client.return_value.download_file.side_effect = lambda bucket, key, path: Path(path).write_bytes(
        b"complete"
    )

    with pytest.warns(FutureWarning, match="CloudFront"):
        cached = boto_utils.cache_model_from_s3("s3://autogluon/chronos-2", boto3_session=session)

    assert (cached / "model.safetensors").read_bytes() == b"complete"


def test_interrupted_cloudfront_refresh_preserves_cached_file(tmp_path, interrupted_cloudfront):
    dest = tmp_path / "bucket" / "prefix" / "model.safetensors"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"previous")

    with pytest.raises(requests.exceptions.ChunkedEncodingError):
        boto_utils.download_model_files_from_cloudfront(
            "https://example.com", "bucket", "prefix", tmp_path, force_download=True
        )

    assert dest.read_bytes() == b"previous"
    assert list(dest.parent.iterdir()) == [dest]
