"""Task 3/6 network tests: shapes, flatten inference, dueling aggregation, grads."""
import torch

from src.networks.q_network import NatureCNN, QNetwork, DuelingQNetwork, build_q_network

OBS_SHAPE = (4, 84, 84)
N_ACTIONS = 8


def test_encoder_flatten_inferred():
    enc = NatureCNN(OBS_SHAPE)
    assert enc.feature_dim == 3136  # 64 * 7 * 7 for 84x84 input
    # And it is inferred, so a different screen size yields a different dim.
    enc_small = NatureCNN((4, 42, 42))
    assert enc_small.feature_dim != enc.feature_dim


def test_qnetwork_output_shape():
    net = QNetwork(OBS_SHAPE, N_ACTIONS)
    x = torch.randint(0, 256, (5, *OBS_SHAPE), dtype=torch.uint8)
    out = net(x)
    assert out.shape == (5, N_ACTIONS)


def test_dueling_output_and_intermediate_shapes():
    net = DuelingQNetwork(OBS_SHAPE, N_ACTIONS)
    x = torch.randint(0, 256, (3, *OBS_SHAPE), dtype=torch.uint8).float()
    features = net.encoder(x / 255.0)
    value = net.value_stream(features)
    advantage = net.advantage_stream(features)
    assert value.shape == (3, 1)
    assert advantage.shape == (3, N_ACTIONS)
    out = net(x)
    assert out.shape == (3, N_ACTIONS)


def test_dueling_aggregation_formula():
    """Q = V + A - mean_a(A); the mean over actions of (Q - V) must be ~0."""
    net = DuelingQNetwork(OBS_SHAPE, N_ACTIONS)
    x = torch.randint(0, 256, (7, *OBS_SHAPE), dtype=torch.uint8)
    with torch.no_grad():
        features = net.encoder(x.float() / 255.0)
        value = net.value_stream(features)              # [7,1]
        q = net(x)
    centered = q - value                                # should equal A - mean_a A
    assert torch.allclose(centered.mean(dim=1), torch.zeros(7), atol=1e-5)


def test_dueling_gradients_reach_both_streams():
    net = DuelingQNetwork(OBS_SHAPE, N_ACTIONS)
    x = torch.randint(0, 256, (4, *OBS_SHAPE), dtype=torch.uint8)
    out = net(x)
    # Asymmetric loss over actions: summing Q over ALL actions cancels the
    # centered advantage, so use a per-action target to exercise both streams.
    target = torch.zeros_like(out)
    loss = (out - target).pow(2).mean() + out[:, 0].mean()
    loss.backward()
    v_grad = net.value_stream[0].weight.grad
    a_grad = net.advantage_stream[0].weight.grad
    assert v_grad is not None and v_grad.abs().sum() > 0
    assert a_grad is not None and a_grad.abs().sum() > 0


def test_build_factory_switch():
    plain = build_q_network(OBS_SHAPE, N_ACTIONS, dueling=False)
    duel = build_q_network(OBS_SHAPE, N_ACTIONS, dueling=True)
    assert isinstance(plain, QNetwork)
    assert isinstance(duel, DuelingQNetwork)


def test_cpu_forward_runs():
    net = build_q_network(OBS_SHAPE, N_ACTIONS, dueling=False).to("cpu")
    x = torch.zeros((2, *OBS_SHAPE), dtype=torch.uint8)
    assert net(x).shape == (2, N_ACTIONS)
