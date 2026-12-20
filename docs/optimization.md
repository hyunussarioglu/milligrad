# Optimization

[API index](api.md)

Use `import milligrad as mg`. For a manual update, clear the old gradients,
compute the loss, run `backward()`, optionally clip the gradients, and call
`optimizer.step()`. Advance a scheduler last to set the rate for the next update.

```pycon
>>> import milligrad as mg
>>> w = mg.Tensor([3, 4], requires_grad=True)
>>> opt = mg.SGD([w], lr=0.1)
>>> opt.zero_grad()
>>> (w ** 2).sum().backward(retain_graph=False)
>>> w.grad.to_list()
[6.0, 8.0]
>>> mg.clip_grad_value_(opt.params, clip_value=5)
>>> opt.step()
>>> w.to_list()
[2.5, 3.5]

```

## Optimizers

`Optimizer(params, lr)` is the base class. Supply an iterable of tensors such
as `model.parameters()`. The optimizer keeps the first occurrence of each
tensor object in `params` and uses one learning rate `lr` for all parameters.

| Constructor | Update rule |
| --- | --- |
| `SGD(params, lr=0.01, momentum=0.0)` | Start velocity `v` at zero. Set `v = momentum * v + grad`, then subtract `lr * v` from the parameter. |
| `Adam(params, lr=0.001, betas=(0.9, 0.999), eps=1e-8)` | Track moving averages of the gradient and its square. With bias-corrected averages `m_hat` and `v_hat`, subtract `lr * m_hat / (sqrt(v_hat) + eps)`. |
| `AdamW(params, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)` | Multiply each active parameter by `1 - lr * weight_decay` before subtracting the Adam update. Decay leaves the gradient averages unchanged. |

Use finite, nonnegative rates, momentum and weight decay. Both Adam variants
require two `betas` in `[0, 1)` and positive, finite `eps`.

- `zero_grad()` sets each parameter's `grad` to `None`.
- `step()` updates parameters and optimizer buffers in place. Each gradient
  must match its parameter's shape. Gradients remain available after the step.
- `state_dict()` returns an independent, JSON-compatible snapshot of the
  settings, buffers and any counters in parameter order. Save weights separately.
- `load_state_dict(state)` validates and restores that snapshot. Use the same
  optimizer type with matching parameter shapes in the original order.

A missing gradient skips the parameter, including momentum and decay. A zero
**tensor** still triggers an update. Adam and AdamW count `step()` calls in `t`
and use each parameter's own update count for bias correction.

```pycon
>>> import milligrad as mg
>>> a, b = mg.Tensor(10), mg.Tensor(10)
>>> opt = mg.AdamW([a, b], lr=0.1, weight_decay=0.5)
>>> a.grad = mg.Tensor(0)
>>> opt.step()
>>> a.item(), b.item(), opt.state_dict()['steps']
(9.5, 10.0, [1, 0])

```

## Gradient clipping

Both functions take a single parameter tensor or an iterable of parameters.
They modify gradients in place, skip missing gradients and visit each shared
gradient storage position once. Use finite, nonnegative limits.

- `clip_grad_norm_(parameters, max_norm, norm_type=2.0, *, error_if_nonfinite=True)`
  returns the global norm **before clipping**, or `0.0` for no gradients.
  Supply a positive order or `math.inf` for the largest absolute component.
  All gradients share the factor `min(1, max_norm / (norm + 1e-6))`. A nonfinite
  norm raises `RuntimeError` before any writes by default. Disabling the check
  can leave nonfinite values in gradients.
- `clip_grad_value_(parameters, clip_value)` clamps each component independently
  to `[-clip_value, clip_value]` and returns `None`. A nonfinite component raises
  `RuntimeError` before any writes.

## Learning rate schedulers

Each scheduler stores the optimizer's current rate as `base_lr` and sets
`optimizer.lr` immediately. `last_epoch` starts at zero and counts completed
scheduler calls. Choose a unit of one batch or one epoch for every duration.
[Training helpers](training.md) accept `scheduler=` and default to
`scheduler_interval="batch"`. Choose `"epoch"` for one call per epoch.

| Constructor | Behavior after warmup |
| --- | --- |
| `LRScheduler(optimizer, warmup_steps=0, start_factor=0.1)` | The base scheduler holds `base_lr` constant. |
| `LinearWarmup(optimizer, warmup_steps, start_factor=0.1)` | Requires at least one warmup step, then holds `base_lr` constant. |
| `StepLR(optimizer, step_size, gamma=0.1, *, warmup_steps=0, start_factor=0.1)` | Multiply the rate by `gamma` every `step_size` calls. |
| `CosineAnnealingLR(optimizer, T_max, eta_min=0.0, *, warmup_steps=0, start_factor=0.1)` | Follow a cosine from `base_lr` to `eta_min` in `T_max` calls, then back to `base_lr` over the next `T_max` calls. The cycle repeats. |

Warmup interpolates linearly from `base_lr * start_factor` to `base_lr` over
`warmup_steps` calls. Zero skips warmup. Use `start_factor` in `[0, 1]`,
nonnegative integer `warmup_steps`, positive integer `step_size` and `T_max`,
and finite, nonnegative `gamma` and `eta_min`.

- `step()` advances the schedule by one call and writes the next `optimizer.lr`.
- `get_last_lr()` returns the scheduled rate as a one-element list.
- `state_dict()` returns the scheduler type, settings and position.
- `load_state_dict(state)` restores a snapshot of the same type and sets the
  associated optimizer's rate. For a complete run, save the optimizer and
  scheduler together in a [checkpoint](training.md).

Here two warmup steps precede the first pair of constant-rate updates.

```pycon
>>> import milligrad as mg
>>> p = mg.Tensor(1, requires_grad=True)
>>> opt = mg.SGD([p], lr=0.8)
>>> schedule = mg.StepLR(opt, step_size=2, gamma=0.5, warmup_steps=2, start_factor=0.25)
>>> rates = []
>>> for _ in range(5):
...     rates.append(opt.lr)
...     opt.zero_grad()
...     (p ** 2).backward(retain_graph=False)
...     opt.step()
...     schedule.step()
>>> rates
[0.2, 0.5, 0.8, 0.8, 0.4]

```
