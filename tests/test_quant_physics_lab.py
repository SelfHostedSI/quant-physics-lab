import unittest
import numpy as np

import quant_crossover_repro as Q


class TestQuantPhysicsLab(unittest.TestCase):
    def test_hadamard_matrix_is_orthonormal(self):
        H = Q.hadamard_matrix(64)
        ident = H @ H.T
        self.assertTrue(np.allclose(ident, np.eye(64), atol=1e-12))

    def test_e2m1_codebook_symmetric(self):
        self.assertTrue(np.allclose(Q.E2M1, -Q.E2M1[::-1]))

    def test_crossover_laws_direction_on_5_seeds(self):
        res = Q.run_repro(5)
        out20 = res["outlier_20x"]
        # Law 1: Hadamard rescues coarse B32/E8M0 MXFP4 by > +3 dB
        self.assertGreater(out20["hadamard_mxfp4_db"] - out20["mxfp4_db"], 3.0)
        # Law 2: Hadamard hurts fine B16/E4M3 NVFP4 on localized 20x spikes
        self.assertLess(out20["hadamard_nvfp4_db"], out20["nvfp4_db"])
        # Law 3: B32/E4M3 beats B32/E8M0 MXFP4 at identical 4.250 bpw
        self.assertGreater(out20["b32_e4m3_db"] - out20["mxfp4_db"], 2.5)
        # Law 4: B8/E4M3 beats B16/FP16Scale at identical 5.000 bpw + 95% bootstrap CI included
        self.assertGreater(out20["b8_e4m3_db"] - out20["b16_fp16scale_db"], 1.5)
        self.assertEqual(set(out20["laws_95ci"].keys()), {
            "law1_hadamard_on_mxfp4",
            "law2_hadamard_on_nvfp4",
            "law3_b32_e4m3_vs_mxfp4_0bpw",
            "law4_b8_e4m3_vs_b16_fp16_5bpw",
        })
        # Gaussian baseline stays invariant under orthogonal rotation
        g = res["gaussian_1x"]
        self.assertLess(abs(g["hadamard_nvfp4_db"] - g["nvfp4_db"]), 0.25)


if __name__ == "__main__":
    unittest.main()
