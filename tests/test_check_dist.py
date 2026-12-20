"""Exercise the release checks without contacting either package index."""

import hashlib
import io
import json

import pytest

from scripts import check_dist


def test_release_requires_a_date_for_the_requested_version():
    notes = "# Changelog\n\n## 0.1.0 (unreleased)\n\n## 0.0.1 (2026-01-02)"
    with pytest.raises(ValueError, match="dated changelog"):
        check_dist.check_release_notes("0.1.0", notes)
    with pytest.raises(ValueError):
        check_dist.check_release_notes("0.1.0", notes.replace("unreleased", "2026-02-30"))
    check_dist.check_release_notes("0.1.0", notes.replace("unreleased", "2026-02-28"))


@pytest.fixture
def artifacts(tmp_path):
    wheel = tmp_path / "stdgrad-0.1.0-py3-none-any.whl"
    source = tmp_path / "stdgrad-0.1.0.tar.gz"
    wheel.write_bytes(b"wheel")
    source.write_bytes(b"source")
    return wheel, source


def test_distributions(tmp_path, artifacts):
    assert check_dist.distributions(tmp_path) == ("0.1.0", *artifacts)
    assert check_dist.distributions(tmp_path, "0.1.0") == ("0.1.0", *artifacts)
    with pytest.raises(ValueError, match="found 0.1.0"):
        check_dist.distributions(tmp_path, "0.1.1")


def test_distributions_rejects_stray_files(tmp_path, artifacts):
    (tmp_path / "notes.txt").touch()
    with pytest.raises(ValueError, match="clean directory"):
        check_dist.distributions(tmp_path)


def test_distributions_rejects_mixed_versions(tmp_path, artifacts):
    artifacts[1].rename(tmp_path / "stdgrad-0.1.1.tar.gz")
    with pytest.raises(ValueError, match="matching"):
        check_dist.distributions(tmp_path)


@pytest.fixture(params=[
    ("pypi", "pypi.org", "files.pythonhosted.org"),
    ("testpypi", "test.pypi.org", "test-files.pythonhosted.org"),
])
def index(request, monkeypatch, artifacts):
    name, host, files_host = request.param
    entries = []
    downloads = {}
    for path in reversed(artifacts):
        url = f"https://{files_host}/packages/{path.name}"
        downloads[url] = path.read_bytes()
        entries.append({
            "filename": path.name, "url": url, "yanked": False,
            "digests": {"sha256": hashlib.sha256(downloads[url]).hexdigest()},
        })

    def urlopen(url, *, timeout):
        if url == f"https://{host}/pypi/stdgrad/0.1.0/json":
            return io.BytesIO(json.dumps({"urls": entries}).encode())
        return io.BytesIO(downloads.pop(url))

    monkeypatch.setattr(check_dist, "urlopen", urlopen)
    return name, entries, downloads


def test_index_checks_both_downloads(index, artifacts):
    name, _, downloads = index
    check_dist.check_index(name, "0.1.0", artifacts)
    assert not downloads


@pytest.mark.parametrize("field,value,error", [
    ("digests", {"sha256": "0" * 64}, "mismatched"),
    ("yanked", True, "Yanked"),
    ("url", "https://example.org/source.tar.gz", "location"),
])
def test_index_rejects_invalid_metadata(index, artifacts, field, value, error):
    name, entries, _ = index
    entries[0][field] = value
    with pytest.raises(ValueError, match=error):
        check_dist.check_index(name, "0.1.0", artifacts)


def test_index_rejects_missing_file(index, artifacts):
    name, entries, _ = index
    entries.pop()
    with pytest.raises(ValueError, match="Unexpected files"):
        check_dist.check_index(name, "0.1.0", artifacts)


def test_index_rejects_changed_download_despite_matching_digest(index, artifacts):
    name, entries, downloads = index
    downloads[entries[0]["url"]] += b"extra"
    with pytest.raises(ValueError, match="Download differs"):
        check_dist.check_index(name, "0.1.0", artifacts)
