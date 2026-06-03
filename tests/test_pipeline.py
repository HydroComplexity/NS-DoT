"""
Verification Tests Module.
Asserts forward-passes for all 8 flag combinations and geoscientific metrics calculation.
"""

import sys
import unittest
import torch
import numpy as np
import pandas as pd
from pathlib import Path

# Add src folder dynamically to path
sys.path.append(str(Path(__file__).parent.parent.resolve()))

from src.models.backbone import make_model
from src.utils import calculate_evaluation_metrics
from src.data.dataset import Seq2SeqTimeSeriesDataset

from src.training.losses import RobustLossWrapper, ProbabilisticGaussianNLLLoss, DeterministicMSELoss

class TestPipeline(unittest.TestCase):
    """
    Tests checking structural integrity and pipeline arithmetic correctness.
    """
    def test_seq2seq_dataset_and_predict(self):
        """
        Verify that Seq2SeqTimeSeriesDataset generates matching shapes
        and Encoder-Decoder autoregressive predict functions correctly.
        """
        history_length = 5
        prediction_horizon = 5
        feature_length = 3
        
        # Create a dummy DataFrame with DOY/TOD fractions and features
        num_points = 50
        df = pd.DataFrame(
            np.random.rand(num_points, 2 + feature_length),
            columns=["DOY_frac", "TOD_frac"] + [f"feat_{i}" for i in range(feature_length)]
        )
        
        dataset = Seq2SeqTimeSeriesDataset(
            df,
            history_length=history_length,
            prediction_horizon=prediction_horizon,
            feature_length=feature_length,
            use_temporal_encodings=True
        )
        
        # Unpack one sample
        src, tgt_input, tgt_target, src_enc_frac, tgt_input_enc_frac, tgt_target_enc_frac = dataset[0]
        
        # Assert shapes (always 3D sequence from dataset)
        self.assertEqual(src.shape, (history_length, feature_length))
        self.assertEqual(tgt_input.shape, (prediction_horizon, feature_length))
        self.assertEqual(tgt_target.shape, (prediction_horizon, feature_length))
        self.assertEqual(src_enc_frac.shape, (history_length, 2))
        
        # Assert recursive prediction shape for Flat=True NS-DoT model
        model_ns = make_model(
            is_decoder_only=False,
            non_stationary=True,
            flat=True,
            history_length=history_length,
            prediction_horizon=prediction_horizon,
            feature_length=feature_length,
            N=1,
            d_model=32,
            d_ff=64,
            h=2,
            dropout=0.0,
            use_temporal_encodings=True
        )
        
        # Mock batch: add batch dimension [Batch=1, SeqLen, ...]
        batch_src = src.unsqueeze(0)
        batch_src_enc = src_enc_frac.unsqueeze(0)
        
        # Predict autoregressively
        pred = model_ns.predict(batch_src, src_enc_frac=batch_src_enc, prediction_horizon=prediction_horizon)
        
        # Unflattened predicted output shape should be [Batch=1, PH=5, FeatureLength=3]
        self.assertEqual(pred.shape, (1, prediction_horizon, feature_length))
        print("Seq2Seq dataset slicing and Encoder-Decoder autoregressive predict -> PASS")

    def test_eight_combinations(self):
        """
        Verify that all 8 model flag combinations compile and execute successfully with both loss functions.
        """
        history_length = 6
        prediction_horizon = 6
        feature_length = 3
        d_model = 64
        d_ff = 128
        h = 4
        
        batch_size = 2
        
        print("\nAsserting forward-passes and loss calculations for 16 combinations (8 models x 2 losses):")
        combination_idx = 1
        
        for is_decoder_only in [True, False]:
            for non_stationary in [True, False]:
                for flat in [True, False]:
                    for loss_type in ["mse", "nll"]:
                        # Create temporal fractional dummy coordinates
                        enc_src = torch.rand(batch_size, history_length, 2)
                        enc_tgt = torch.rand(batch_size, prediction_horizon, 2)
                        
                        src = torch.rand(batch_size, history_length, feature_length)
                        tgt_in = torch.rand(batch_size, prediction_horizon, feature_length)
                        
                        seq_len = history_length if is_decoder_only else prediction_horizon
                        expected_shape = (batch_size, seq_len, feature_length)
                            
                        # Compile model factory (defaulting to "mean" normalization)
                        model = make_model(
                            is_decoder_only=is_decoder_only,
                            non_stationary=non_stationary,
                            flat=flat,
                            history_length=history_length,
                            prediction_horizon=prediction_horizon,
                            feature_length=feature_length,
                            N=1,
                            d_model=d_model,
                            d_ff=d_ff,
                            h=h,
                            dropout=0.0,
                            use_temporal_encodings=True,
                            normalization_method="mean"
                        )
                        
                        # Set up loss wrapper
                        if loss_type == "nll":
                            loss_func = RobustLossWrapper(ProbabilisticGaussianNLLLoss())
                        else:
                            loss_func = RobustLossWrapper(DeterministicMSELoss())
                        
                        # Run Forward Pass and Loss calculation
                        try:
                            if is_decoder_only:
                                pred = model(src, enc_src)
                            else:
                                pred = model(src, tgt_in, enc_src, enc_tgt)
                                
                            # Assert shape correctness
                            if non_stationary and is_decoder_only:
                                # Non-Stationary Decoder-Only returns [mean, log_sigma]
                                mean_out, log_sigma_out = pred[0], pred[1]
                                self.assertEqual(mean_out.shape, expected_shape)
                                self.assertEqual(log_sigma_out.shape, expected_shape)
                            else:
                                # Standard outputs
                                pred_val = pred[0] if isinstance(pred, (list, tuple)) else pred
                                self.assertEqual(pred_val.shape, expected_shape)
                            
                            # Verify loss calculation compatibility
                            tgt_target = torch.rand(batch_size, seq_len, feature_length)
                            loss = loss_func(pred, tgt_target)
                            
                            # Verify that the loss calculates to a valid scalar value
                            self.assertEqual(loss.dim(), 0)
                            self.assertFalse(torch.isnan(loss))
                                
                            print(f"  Combination {combination_idx}/16 (dec={is_decoder_only}, ns={non_stationary}, flat={flat}, loss={loss_type}) -> PASS")
                        except Exception as e:
                            print(f"  Combination {combination_idx}/16 (dec={is_decoder_only}, ns={non_stationary}, flat={flat}, loss={loss_type}) -> FAIL with: {e}")
                            raise e
                            
                        combination_idx += 1

    def test_metrics_evaluation(self):
        """
        Verify that multivariate time series metrics (NSE, D_KL, RMSE) compute correct results.
        """
        samples = 100
        features = 2
        
        # Perfect correlation prediction test
        obs = torch.randn(samples, features)
        pred = obs.clone()
        
        metrics = calculate_evaluation_metrics(pred, obs)
        
        # Under perfect correlation, RMSE should be 0.0, and NSE should be 1.0
        np.testing.assert_almost_equal(metrics['rmse'], np.zeros(features), decimal=4)
        np.testing.assert_almost_equal(metrics['nse'], np.ones(features), decimal=4)
        print("Multivariate time series metric calculation -> PASS")

if __name__ == "__main__":
    unittest.main()
