"""Optional float64 reference checks for training utilities."""

import pytest

import milligrad as mg

torch = pytest.importorskip("torch", minversion="2.0")


def parameters():
    values = ([1.5, -0.8], [-2.0], [0.4])
    actual = [mg.Tensor(v, requires_grad=True) for v in values]
    reference = [torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in values]
    return actual, reference


def set_gradients(params, refs, gradients):
    for p, ref, grad in zip(params, refs, gradients, strict=True):
        p.grad = mg.Tensor(grad) if grad is not None else None
        ref.grad = torch.tensor(grad, dtype=torch.float64) if grad is not None else None


@pytest.mark.parametrize("name", ["Adam", "AdamW"])
def test_adam_updates(name):
    params, refs = parameters()
    options = dict(lr=0.03, betas=(0.8, 0.95), eps=1e-6)
    if name == "AdamW":
        options["weight_decay"] = 0.2
    actual = getattr(mg, name)(params, **options)
    reference = getattr(torch.optim, name)(refs, **options)
    # Missing gradients skip a parameter. Explicit zeros advance its step
    # counter and, for AdamW, still apply weight decay.
    for gradients in [
        ([0.3, -0.7], None, None),
        (None, [0.8], None),
        ([0.0, 0.0], [0.0], None),
        ([-0.6, 0.2], [0.1], None),
    ]:
        set_gradients(params, refs, gradients)
        actual.step()
        reference.step()
        for p, ref in zip(params, refs):
            assert p.to_list() == pytest.approx(ref.tolist(), abs=1e-12, rel=1e-12)


@pytest.mark.parametrize("norm", [1, 2, float("inf"), None], ids=["l1", "l2", "inf", "value"])
def test_clipping(norm):
    params, refs = parameters()
    set_gradients(params, refs, ([3.0, -4.0], [0.5], None))
    if norm is None:
        mg.clip_grad_value_(params, 1.5)
        torch.nn.utils.clip_grad_value_(refs, 1.5)
    else:
        actual = mg.clip_grad_norm_(params, 1.5, norm_type=norm)
        expected = torch.nn.utils.clip_grad_norm_(refs, 1.5, norm_type=norm)
        assert actual == pytest.approx(expected.item(), rel=1e-12)
    for p, ref in zip(params, refs):
        if ref.grad is None:
            assert p.grad is None
        else:
            assert p.grad.to_list() == pytest.approx(ref.grad.tolist(), abs=1e-12, rel=1e-12)


@pytest.mark.parametrize("name, warmup_steps", [
    ("LinearWarmup", 3),
    ("StepLR", 0), ("StepLR", 3),
    ("CosineAnnealingLR", 0), ("CosineAnnealingLR", 3),
])
def test_learning_rates(name, warmup_steps):
    params, refs = parameters()
    opt = mg.SGD(params, lr=0.2)
    ref_opt = torch.optim.SGD(refs, lr=0.2)
    options = {
        "LinearWarmup": {},
        "StepLR": dict(step_size=2, gamma=0.4),
        "CosineAnnealingLR": dict(T_max=4, eta_min=0.01),
    }[name]
    schedule = getattr(mg, name)(opt, warmup_steps=warmup_steps, start_factor=0.25, **options)

    lr = torch.optim.lr_scheduler
    phases = []
    if warmup_steps:
        phases.append(lr.LinearLR(ref_opt, start_factor=0.25, end_factor=1.0, total_iters=warmup_steps))
    if name != "LinearWarmup":
        phases.append(getattr(lr, name)(ref_opt, **options))
    reference = phases[0] if len(phases) == 1 else lr.SequentialLR(ref_opt, phases, [warmup_steps])

    # Include the first update's rate and a full cosine cycle after warmup.
    for step in range(13):
        if step:
            opt.step()
            ref_opt.step()
            schedule.step()
            reference.step()
        assert opt.lr == pytest.approx(ref_opt.param_groups[0]["lr"], rel=1e-12), f"step {step}"
        assert schedule.get_last_lr() == pytest.approx(reference.get_last_lr(), rel=1e-12)
