import json
from pathlib import Path

from benchmarks.adversarial.generate import DEFAULT_GOLDEN
from benchmarks.adversarial.perturb import FAMILIES
from ml.data.manifest import DEFAULT_MANIFEST, read_manifest, split_sha256

ROOT = Path(__file__).resolve().parents[2]


def test_committed_manifest_pins_the_declared_set() -> None:
    golden = json.loads((ROOT / DEFAULT_GOLDEN).read_text(encoding="utf-8"))
    assert golden["seed"] == 1337
    assert golden["test_split_sha256"] == split_sha256(read_manifest(ROOT / DEFAULT_MANIFEST), "test")
    assert (golden["n_toxic"], golden["n_normal"]) == (800, 800)
    assert golden["families"] == {family: 1600 for family in FAMILIES}
    assert set(golden["files"]) == {f"{name}.jsonl" for name in ("clean", *FAMILIES)}
    assert golden["sample_labels"]["NORMAL"] == 800
    assert sum(golden["sample_labels"].values()) == 1600
