import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from count_rfdetr_flops import dense_macs


class DenseOperationCountingTests(unittest.TestCase):
    def test_broadcast_batch_matmul(self):
        self.assertEqual(dense_macs('MatMul',[[2,3,4],[4,5]],[2,3,5]),120)

    def test_grouped_convolution_uses_weight_input_channels(self):
        self.assertEqual(dense_macs('Conv',[[1,8,7,7],[12,4,3,3]],[1,12,5,5],{'group':2}),10800)

    def test_transposed_gemm(self):
        self.assertEqual(dense_macs('Gemm',[[4,6],[4,5]],[6,5],{'transA':1}),120)

    def test_contracting_dimension_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):dense_macs('MatMul',[[3,4],[5,6]],[3,6])


if __name__=='__main__':unittest.main()
