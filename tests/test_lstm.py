import torch
from omegaconf import OmegaConf

from bbc.lstm import OOV, PAD, Vocab, build_model, encode_texts, train_lstm

CFG = OmegaConf.create(
    {
        "vocab_size": 50,
        "max_len": 6,
        "embedding_dim": 8,
        "hidden_size": 8,
        "bidirectional": True,
        "spatial_dropout": 0.1,
        "dropout": 0.1,
        "dense_size": 8,
        "pooling": "max",
        "batch_size": 4,
        "epochs": 2,
        "learning_rate": 0.01,
        "val_size": 0.25,
        "patience": 2,
        "lr_patience": 1,
        "lr_factor": 0.5,
        "device": "cpu",
        "num_threads": 1,
    }
)


def test_vocab_is_deterministic_and_reserves_pad_and_oov():
    v = Vocab.build(["b a", "a c", "c a"], size=10)
    assert v.itos[:2] == ["<pad>", "<unk>"]
    assert v.itos[2:] == ["a", "c", "b"]  # by frequency, ties alphabetically
    assert v.encode("a zzz", 5) == [2, OOV]
    assert Vocab.from_dict(v.to_dict()).itos == v.itos


def test_encode_pads_and_truncates():
    v = Vocab.build(["a b c d"], size=10)
    ids, lengths = encode_texts(v, ["a b c d", "a", ""], max_len=3)
    assert ids.shape == (3, 3)
    assert lengths.tolist() == [3, 1, 1]
    assert ids[1].tolist()[1:] == [PAD, PAD]


def test_forward_shape():
    model = build_model(vocab_size=20, n_classes=5, cfg=CFG)
    out = model(torch.randint(1, 20, (4, 6)), torch.tensor([6, 3, 1, 2]))
    assert out.shape == (4, 5)


def test_tiny_training_is_reproducible():
    texts = [
        "goal match team",
        "market shares profit",
        "film actor award",
        "phone software net",
    ] * 6
    labels = ["sport", "business", "entertainment", "tech"] * 6
    classes = ["business", "entertainment", "politics", "sport", "tech"]
    r1 = train_lstm(texts, labels, texts[:4], classes, CFG, seed=3)
    r2 = train_lstm(texts, labels, texts[:4], classes, CFG, seed=3)
    assert r1.test_pred == r2.test_pred
    assert [h["train_loss"] for h in r1.history] == [h["train_loss"] for h in r2.history]
