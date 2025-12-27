# Bounded Dynamism

This document defines how dynamic shapes are supported without unbounded variant growth.

## Shape classes

A shape class is a pre-declared bucket of compatible inputs. Each request must map to
an existing class, or it is rejected or routed to a compat path.

A shape class is identified by:

- model_id
- batch size bucket
- max_prompt_len
- max_decode_len
- kv page size
- kernel variant id

## Admission rules

- The host chooses a shape_class_id at enqueue time.
- The runtime validates the request against the class limits.
- If the request exceeds limits, the runtime returns UNSUPPORTED_SHAPE.

## Variant caps

- Each model has a fixed number of shape classes at load time.
- New classes are not created at runtime unless explicitly enabled.
- The cap is part of the ABI limits.

## Failure modes

- Exceed class limits: UNSUPPORTED_SHAPE
- Exceed memory limits: OOM
- Invalid class id: INTERNAL_ERROR

## Compat path

If enabled, the host may choose a compat plan for requests that do not fit any class.
Compat plans do not extend the fast-path class set and can be rate-limited.
