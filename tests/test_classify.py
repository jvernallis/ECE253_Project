import numpy as np
import pytest

from src.classify.models import DummyClassifier, FrozenClassifier


def test_dummy_classifier_deterministic(cat_rgb, sharp_rgb):
    clf = DummyClassifier(seed=0)
    p = clf.predict_proba([cat_rgb, sharp_rgb])
    assert p.shape == (2, 1000) and np.allclose(p.sum(1), 1, atol=1e-5)
    assert np.allclose(p, DummyClassifier(seed=0).predict_proba([cat_rgb, sharp_rgb]))


@pytest.mark.weights
def test_resnet50_frozen_and_recognizes_cat(cat_rgb):
    clf = FrozenClassifier("resnet50", device="cpu", batch_size=2)
    before = clf.state_fingerprint()
    assert all(not p.requires_grad for p in clf._model.parameters())
    assert not clf._model.training
    p = clf.predict_proba([cat_rgb, cat_rgb[:, ::-1].copy()])
    assert p.shape == (2, 1000)
    assert set(p.argmax(1)) <= {281, 282, 283, 285, 287}  # tabby/tiger/Persian/Egyptian cat/lynx
    assert clf.state_fingerprint() == before


@pytest.mark.weights(model="vit_b_16")
def test_vit_recognizes_cat(cat_rgb):
    clf = FrozenClassifier("vit_b_16", device="cpu", batch_size=1)
    assert clf.predict_proba([cat_rgb]).argmax() in {281, 282, 283, 285, 287}
