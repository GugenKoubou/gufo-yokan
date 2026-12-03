"""Check that the pinned DFlash2 converter exports a complete BF16 schema."""

import struct
import unittest

from convert_dflash2 import HEADER_ALIGNMENT, encode_header, specs, validate_specs


class ConverterTest(unittest.TestCase):
    def test_supported_schema(self):
        tensors = specs()
        self.assertEqual(len(tensors), 81)
        self.assertEqual(tensors["fc.weight"].shape, (2304, 9216))
        self.assertEqual(tensors["layers.4.self_attn.q_proj.weight"].shape, (4096, 2304))
        self.assertEqual(tensors["candidate_selector.predecessor_codebook"].shape, (201024, 256))

    def test_alignment_and_encoding(self):
        header, offsets = encode_header(specs())
        self.assertEqual(len(header) % HEADER_ALIGNMENT, 0)
        self.assertEqual(struct.unpack_from("<4sIQQ", header), (b"GGUF", 3, 81, 2))
        self.assertTrue(all(offset % HEADER_ALIGNMENT == 0 for offset in offsets.values()))

    def test_invalid_tensor_rejected(self):
        declared = {
            name: ("BF16", tensor.shape, (0, 1)) for name, tensor in specs().items()
        }
        validate_specs(declared)
        name = "layers.4.attention_conv.base_kernel"
        declared[name] = ("BF16", (2304, 2, 2), (0, 1))
        with self.assertRaisesRegex(ValueError, name):
            validate_specs(declared)


if __name__ == "__main__":
    unittest.main()
