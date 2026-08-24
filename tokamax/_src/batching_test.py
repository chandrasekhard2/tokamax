# Copyright 2025 DeepMind Technologies Limited. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Batching utility tests."""

from absl.testing import absltest
import jax
from jax.experimental import hijax
import jax.numpy as jnp
import numpy as np
from tokamax._src import batching


class _RecordVmapPrimitive(batching.ExpandWithVmapData):
  """Test primitive that records the captured vmap stack upon expansion."""

  def __init__(self, in_aval, recorder):
    self.in_avals = (in_aval,)
    self.out_aval = in_aval
    self.params = {}
    self._recorder = recorder
    super().__init__()

  def expand_with_vmap_data(self, vmap_data, *args):
    (x,) = args
    self._recorder.append(
        tuple(
            (
                axis_data.size,
                axis_data.name if isinstance(axis_data.name, str) else None,
                in_dims,
            )
            for axis_data, in_dims in vmap_data
        )
    )
    return x * 2.0

  def batch_dim_rule(self, axis_data, in_dims):
    return in_dims[0]

  def jvp(self, primals, tangents):
    return jax.jvp(self.expand, primals, tangents)

  vjp_fwd, vjp_bwd_retval = batching.vjp_from_expand


class BatchingTest(absltest.TestCase):

  def test_expand_with_vmap_data_squeezes_unit_axes(self):
    """Checks that `ExpandWithVmapData` squeezes a vmap axis of size 1."""

    class _StrictBatchMul(hijax.HiPrim):

      def __init__(self, a_aval, b_aval):
        self.in_avals = (a_aval, b_aval)
        self.out_aval = a_aval
        self.params = {}
        super().__init__()

      def expand(self, *args):
        a_val, b_val = args
        return a_val * b_val.astype(a_val.dtype)

      def batch(self, axis_data, args, dims):
        del axis_data, args, dims  # Unused.
        raise AssertionError('inner vmap rule must not run for a unit axis')

      def jvp(self, primals, tangents):
        return jax.jvp(
            self.expand,
            jax.tree.map(jnp.asarray, primals),
            batching.to_array(tangents),
        )

      vjp_fwd, vjp_bwd_retval = hijax.vjp_from_jvp

    def inner(a_val, b_val):
      return _StrictBatchMul(jax.typeof(a_val), jax.typeof(b_val))(a_val, b_val)

    seen_batched_args = []

    class _UnitSqueezePrim(batching.ExpandWithVmapData):

      def __init__(self, a_aval, b_aval):
        self.in_avals = (a_aval, b_aval)
        self.out_aval = a_aval
        self.params = {}
        super().__init__()

      def expand_with_vmap_data(self, vmap_data, *args):
        a_val, b_val = args
        batched = tuple(
            batching.BatchedShapeDtype(x.shape, x.dtype, ())
            for x in (a_val, b_val)
        )
        for axis_data, dims in vmap_data:
          batched = tuple(
              batching.BatchedShapeDtype(
                  x.shape,
                  x.dtype,
                  (*x.vmap_axes, None if d is None else (d, axis_data.size)),
              )
              for x, d in zip(batched, dims, strict=True)
          )
        seen_batched_args.append(batched)
        return inner(a_val, b_val)

      def batch_dim_rule(self, axis_data, in_dims):
        del axis_data
        return None if all(d is None for d in in_dims) else 0

      def jvp(self, primals, tangents):
        return jax.jvp(
            self.expand,
            jax.tree.map(jnp.asarray, primals),
            batching.to_array(tangents),
        )

      vjp_fwd, vjp_bwd_retval = batching.vjp_from_expand

    def f(a_in, b_in):
      return _UnitSqueezePrim(jax.typeof(a_in), jax.typeof(b_in))(a_in, b_in)

    a = jnp.arange(12, dtype=jnp.float32).reshape(3, 4)
    b = jnp.flip(a)
    expected = a * b

    def expected_batched_args(vmap_axes):
      return tuple(
          batching.BatchedShapeDtype(x.shape, x.dtype, vmap_axes)
          for x in (a, b)
      )

    with self.subTest('unit_axis'):
      out = jax.vmap(f)(a[None], b[None])
      np.testing.assert_array_equal(out, expected[None])
      self.assertEqual(seen_batched_args[-1], expected_batched_args(((0, 1),)))

    with self.subTest('unit_axis_with_unbatched_arg'):
      out = jax.vmap(f, in_axes=(0, None))(a[None], b)
      np.testing.assert_array_equal(out, expected[None])
      self.assertEqual(
          seen_batched_args[-1],
          (
              batching.BatchedShapeDtype(a.shape, a.dtype, ((0, 1),)),
              batching.BatchedShapeDtype(b.shape, b.dtype, (None,)),
          ),
      )

    with self.subTest('unit_axis_vmap_grad'):
      grad_ab = jax.grad(lambda x, y: jnp.sum(f(x, y)), argnums=(0, 1))
      da, db = jax.vmap(grad_ab)(a[None], b[None])
      np.testing.assert_array_equal(da, b[None])
      np.testing.assert_array_equal(db, a[None])
      self.assertEqual(seen_batched_args[-1], expected_batched_args(((0, 1),)))
      da_only = jax.vmap(jax.grad(lambda x, y: jnp.sum(f(x, y)), argnums=0))(
          a[None], b[None]
      )
      np.testing.assert_array_equal(da_only, b[None])
      b_i32 = jnp.ones((1, 3, 4), dtype=jnp.int32)
      da_with_int = jax.vmap(
          jax.grad(lambda x, idx: jnp.sum(f(x, idx)), argnums=0)
      )(a[None], b_i32)
      np.testing.assert_array_equal(da_with_int, jnp.ones_like(a[None]))

    with self.subTest('axis_of_size_2_still_batches'):
      with self.assertRaisesRegex(
          AssertionError, 'inner vmap rule must not run for a unit axis'
      ):
        jax.vmap(f)(jnp.stack([a, b]), jnp.stack([b, a]))

    with self.subTest('nested_unit_axes'):
      out = jax.vmap(jax.vmap(f))(a[None, None], b[None, None])
      np.testing.assert_array_equal(out, expected[None, None])
      self.assertEqual(
          seen_batched_args[-1], expected_batched_args(((0, 1), (0, 1)))
      )

    with self.subTest('nested_axis_of_size_2_still_batches'):
      stacked = (jnp.stack([a, b]), jnp.stack([b, a]))
      for unit_axis in (0, 1):
        args = tuple(jnp.expand_dims(x, unit_axis) for x in stacked)
        with self.assertRaisesRegex(
            AssertionError, 'inner vmap rule must not run for a unit axis'
        ):
          jax.vmap(jax.vmap(f))(*args)

  def test_batched_shape_dtype_equality(self):
    x = jax.ShapeDtypeStruct((3, 4), jnp.float32)
    x_batched = batching.BatchedShapeDtype((3, 4), jnp.float32, vmap_axes=())
    x_batched_vmap = batching.BatchedShapeDtype(
        (4,), jnp.float32, vmap_axes=((0, 3),)
    )

    self.assertEqual(x_batched, x_batched)
    self.assertEqual(x_batched_vmap, x_batched_vmap)
    self.assertEqual(x_batched, x)
    self.assertEqual(x, x_batched)
    self.assertNotEqual(x_batched, x_batched_vmap)
    self.assertNotEqual(x_batched_vmap, x_batched)
    self.assertNotEqual(x, x_batched_vmap)
    self.assertNotEqual(x_batched_vmap, x)

  def test_vmap_stack(self):
    with self.subTest('no_vmap'):
      recorded = []
      x = jnp.ones((4, 8), jnp.float32)
      prim = _RecordVmapPrimitive(
          jax.core.ShapedArray((8,), jnp.float32), recorded
      )
      np.testing.assert_allclose(prim(x), x * 2.0)
      self.assertEqual(recorded, [()])

    with self.subTest('single_vmap'):
      recorded = []
      x = jnp.ones((4, 8), jnp.float32)
      prim = _RecordVmapPrimitive(
          jax.core.ShapedArray((8,), jnp.float32), recorded
      )
      out = jax.vmap(prim, in_axes=0)(x)
      np.testing.assert_allclose(out, x * 2.0)
      self.assertEqual(recorded, [((4, None, (0,)),)])

    with self.subTest('nested_vmap'):
      recorded = []
      x = jnp.ones((2, 3, 4), jnp.float32)
      prim = _RecordVmapPrimitive(
          jax.core.ShapedArray((4,), jnp.float32), recorded
      )
      out = jax.vmap(jax.vmap(prim, in_axes=0), in_axes=1)(x)
      self.assertEqual(out.shape, (3, 2, 4))
      np.testing.assert_allclose(out, jnp.transpose(x * 2.0, (1, 0, 2)))
      self.assertEqual(recorded, [((3, None, (1,)), (2, None, (0,)))])

    with self.subTest('jvp'):
      recorded = []
      x = jnp.ones((4, 8), jnp.float32)
      x_dot = jnp.ones((4, 8), jnp.float32)
      prim = _RecordVmapPrimitive(
          jax.core.ShapedArray((8,), jnp.float32), recorded
      )
      primals_out, tangents_out = jax.jvp(
          jax.vmap(prim, in_axes=0), (x,), (x_dot,)
      )
      np.testing.assert_allclose(primals_out, x * 2.0)
      np.testing.assert_allclose(tangents_out, x_dot * 2.0)
      self.assertEqual(recorded, [((4, None, (0,)),)])

    with self.subTest('vjp'):
      recorded = []
      x = jnp.ones((4, 8), jnp.float32)
      prim = _RecordVmapPrimitive(
          jax.core.ShapedArray((8,), jnp.float32), recorded
      )
      primals_out, vjp_fn = jax.vjp(jax.vmap(prim, in_axes=0), x)
      (grad,) = vjp_fn(jnp.ones((4, 8), jnp.float32))
      np.testing.assert_allclose(primals_out, x * 2.0)
      np.testing.assert_allclose(grad, jnp.full((4, 8), 2.0))
      self.assertEqual(recorded, [((4, None, (0,)),), ((4, None, (0,)),)])

    with self.subTest('named_axes'):
      recorded = []
      x = jnp.ones((4, 8), jnp.float32)
      prim = _RecordVmapPrimitive(
          jax.core.ShapedArray((8,), jnp.float32), recorded
      )
      out = jax.vmap(prim, in_axes=0, axis_name='i')(x)
      np.testing.assert_allclose(out, x * 2.0)
      self.assertEqual(recorded, [((4, 'i', (0,)),)])

  def test_vmap_stack_vmap_of_grad(self):
    with self.subTest('nested_vmap_around_grad'):
      recorded = []
      x = jnp.ones((2, 3, 4), jnp.float32)
      prim = _RecordVmapPrimitive(
          jax.core.ShapedArray((4,), jnp.float32), recorded
      )
      loss = lambda y: jnp.sum(jax.vmap(prim, in_axes=0)(y))
      grad = jax.vmap(jax.grad(loss), in_axes=1)(x)
      np.testing.assert_allclose(grad, jnp.full((3, 2, 4), 2.0))
      expected_stack = ((3, None, (1,)), (2, None, (0,)))
      self.assertEqual(recorded, [expected_stack, expected_stack])

    with self.subTest('higher_order_grad'):
      recorded = []
      x = jnp.arange(4, dtype=jnp.float32)
      prim = _RecordVmapPrimitive(
          jax.core.ShapedArray((), jnp.float32), recorded
      )
      d2 = jax.vmap(jax.grad(jax.grad(lambda y: prim(y) ** 2)))(x)
      np.testing.assert_allclose(d2, jnp.full((4,), 8.0))
      self.assertNotEmpty(recorded)
      for entry in recorded:
        self.assertEqual(entry, ((4, None, (0,)),))

    with self.subTest('nested_grad'):
      recorded = []
      prim = _RecordVmapPrimitive(
          jax.core.ShapedArray((4,), jnp.float32), recorded
      )
      x = jnp.arange(24, dtype=jnp.float32).reshape(2, 3, 4)
      inner_grad = jax.vmap(jax.grad(lambda z: jnp.sum(prim(z) ** 2)))
      outer_grad = jax.vmap(jax.grad(lambda y: jnp.sum(inner_grad(y))))(x)
      np.testing.assert_allclose(outer_grad, jnp.full((2, 3, 4), 8.0))
      self.assertNotEmpty(recorded)
      for entry in recorded:
        self.assertEqual(entry, ((2, None, (0,)), (3, None, (0,))))

    with self.subTest('non_diff_output_cotangent'):

      class _TupleOutPrim(batching.ExpandWithVmapData):

        def __init__(self, in_aval):
          self.in_avals = (in_aval,)
          self.out_aval = (
              in_aval,
              jax.core.ShapedArray(in_aval.shape, jnp.int32),
          )
          self.params = {}
          super().__init__()

        def expand_with_vmap_data(self, vmap_data, *args):
          del vmap_data
          (x,) = args
          return x * 2.0, jnp.zeros(x.shape, jnp.int32)

        def batch_dim_rule(self, axis_data, in_dims):
          del axis_data
          return (in_dims[0], in_dims[0])

        vjp_fwd, vjp_bwd_retval = batching.vjp_from_expand

      for batch_size in (1, 4):
        x = jnp.ones((batch_size, 3), jnp.float32)
        fn = lambda a: _TupleOutPrim(jax.typeof(a))(a)[0].sum()
        g = jax.jit(jax.vmap(jax.grad(fn)))(x)
        np.testing.assert_allclose(g, jnp.full_like(x, 2.0))

  def test_shard_map_with_closed_over_const(self):
    recorded = []
    const = jnp.ones((4,), jnp.float32)
    x = jnp.ones((jax.device_count(), 4), jnp.float32)
    prim = _RecordVmapPrimitive(
        jax.core.ShapedArray((1, 4), jnp.float32), recorded
    )
    mesh = jax.sharding.Mesh(np.array(jax.devices()), ('i',))
    spec = jax.sharding.PartitionSpec('i')

    @jax.jit
    def fn(arr):
      return jax.shard_map(
          lambda a: prim(a) + const,
          mesh=mesh,
          in_specs=spec,
          out_specs=spec,
      )(arr)

    np.testing.assert_allclose(fn(x), x * 2.0 + 1.0)


if __name__ == '__main__':
  absltest.main()
