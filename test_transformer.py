import torch

from transformer import Encoder, SelfAttention, make_batch


def test_attention_rows_sum_to_one_and_causal_mask():
    torch.manual_seed(0)
    att = SelfAttention(16, 4)
    _, a = att(torch.randn(2, 5, 16), causal=True)
    assert torch.allclose(a.sum(-1), torch.ones(2, 4, 5), atol=1e-5)
    assert (a.triu(1) == 0).all()


def test_shapes():
    m = Encoder(vocab=10, seq_len=10)
    x, y = make_batch(3)
    logits, maps = m(x)
    assert logits.shape == (3, 10, 10) and len(maps) == 2 and maps[0].shape == (3, 4, 10, 10)
    assert torch.equal(y, x.sort(1).values)
