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

Note: `kv_page_size` is fixed per model (defined in ModelSpec), not per shape class.
The `kernel_variant_id` was removed; kernel selection is handled by the Plan, not by
shape classes. Shape classes only validate that a request fits within declared bounds.

```c
struct ShapeClass {
  uint32_t shape_class_id;
  uint32_t model_id;
  uint32_t batch_size_min;
  uint32_t batch_size_max;
  uint32_t max_prompt_len;
  uint32_t max_decode_len;
  uint32_t flags;              // reserved
};
```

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

## Shape class query

The host can query available shape classes via the QUERY_SHAPE_CLASSES command:

```c
struct QueryShapeClassesCmd {
  uint32_t cmd_type;           // CMD_QUERY_SHAPE_CLASSES
  uint32_t model_id;           // which model to query
};

struct QueryShapeClassesCompletion {
  uint32_t completion_type;
  uint32_t status;
  uint32_t model_id;
  uint32_t num_classes;
  ShapeClass classes[];        // array of available shape classes
};
```

This allows the host to:
1. Discover what shape classes are available for a model
2. Select the appropriate shape_class_id for a request
3. Validate requests before submission

## Shape class selection

The host is responsible for selecting shape_class_id. Typical strategies:

1. **Exact fit**: Find smallest class that fits the request
2. **Fixed class**: Use one class for all requests (simplest)
3. **Bucketed**: Pre-bucket requests by size, use corresponding class

The runtime validates the request against the chosen class. If validation fails
(e.g., prompt_len > max_prompt_len), the request is rejected with UNSUPPORTED_SHAPE.
