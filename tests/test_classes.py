from torchvision.models import ResNet50_Weights, ViT_B_16_Weights

from src.common.classes import check_against_categories, load_classes


def test_thirty_classes_match_torchvision():
    classes = load_classes()
    assert len(classes) == 30
    for w in (ResNet50_Weights.IMAGENET1K_V2, ViT_B_16_Weights.IMAGENET1K_V1):
        assert check_against_categories(classes, w.meta["categories"]) == []


def test_confusables_are_not_class_indices():
    classes = load_classes()
    idx = {c.imagenet_idx for c in classes}
    for c in classes:
        assert not set(c.confusable) & idx


def test_check_detects_mismatch():
    classes = load_classes()
    cats = list(ResNet50_Weights.IMAGENET1K_V2.meta["categories"])
    cats[classes[0].imagenet_idx] = "something else"
    assert check_against_categories(classes, cats)
