import csv
import io
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from utils import epoch
from utils.tools import RateDistortionLoss_MM


class WrongIRMetricsTest(unittest.TestCase):
    def setUp(self):
        # The wrong reconstruction has different errors inside and outside the mask.
        image = torch.ones(1, 3, 32, 32)
        mask = torch.zeros_like(image)
        mask[..., :16] = 1
        self.data = [[dict(data=x, file=['sample.png'], modal=[name]) for x, name in (
            (image, 'visible'), (image * .8, 'infrared'), (mask, 'mask'),
            (image * .2, 'infrared_fake'))]]
        padded = torch.zeros(1, 3, 64, 64)
        wrong = padded.clone()
        wrong[..., 16:48, 16:32] = 102.25 / 255
        wrong[..., 16:48, 32:48] = 1.2
        outputs = [dict(x1_hat=padded, x2_hat=padded), dict(x1_hat=padded, x2_hat=wrong)]
        self.model = Mock()
        self.model.parameters.return_value = iter([image])
        self.model.forward_encode.return_value = (None, None, None, {'y1': torch.tensor(.5)})
        self.model.forward_decode.side_effect = outputs
        self.model.compress.return_value = [{'strings': [[b'a'], [b'b']]}] * 2
        self.model.decompress.side_effect = outputs
        metric = torch.nn.L1Loss()
        metric.metric_name = 'mae'
        iqa = patch.object(epoch.pyiqa, 'create_metric', return_value=metric)
        iqa.start()
        self.addCleanup(iqa.stop)
        # After 8-bit rounding and clipping, the absolute errors are 0.2 and 0.8.
        self.psnr = -10 * math.log10((.2 ** 2 + .8 ** 2) / 2)

    def test_entropy_csv(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            epoch.test_epoch_save(1, self.data, self.model, RateDistortionLoss_MM(), 256,
                                  logdir=Path(directory), save_fn=Mock(), main_only=True)
            with (Path(directory) / 'result.csv').open() as f:
                sample, average = csv.DictReader(f)
        self.assertEqual(average['file_name'], 'average')
        for row in (sample, average):
            self.assertNotIn(None, row)
            self.assertNotIn(None, row.values())
            self.assertAlmostEqual(float(row['psnr2_wrong_full']), self.psnr, places=5)
            self.assertAlmostEqual(float(row['iqa2_wrong_full']), .5, places=5)
            self.assertGreater(float(row['psnr2_wrong']), self.psnr)

    def test_real_coding_empty_mask(self):
        self.data[0][2]['data'].zero_()
        with patch.object(torch.cuda, 'Event') as event, patch.object(torch.cuda, 'synchronize'), \
             redirect_stdout(io.StringIO()) as output:
            event.return_value.elapsed_time.return_value = 1.
            epoch.inference_epoch(1, self.data, self.model, RateDistortionLoss_MM())
        self.assertIn('PSNR2_W (dB): 100.0000', output.getvalue())
        self.assertIn(f'PSNR2_W_FULL (dB): {self.psnr:.4f}', output.getvalue())
        self.assertIn('mae2_W_FULL: 0.500000', output.getvalue())
