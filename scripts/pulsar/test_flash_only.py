import json, os, unittest
from unittest.mock import Mock, patch
import _deepseek as ds
import test_pipeline_continuity as fixtures

class FlashOnly(unittest.TestCase):
    def test_efforts(self):
        for level in ('low','high','max'):
            opener=Mock()
            opener.open.return_value=fixtures.PassAContent.envelope('ok')
            with patch.dict(os.environ,{'TRADING_DEEPSEEK_EFFORT':level}), patch.object(ds,'_key',return_value='fixture'), patch.object(ds,'deepseek_opener',return_value=opener):
                ds.ask('fixture')
                body=json.loads(opener.open.call_args.args[0].data)
                self.assertEqual((body['model'],body['reasoning_effort']),('deepseek-flash',level))

    def test_reject_pro_or_invalid_effort_before_dispatch(self):
        with patch.object(ds,'deepseek_opener') as op, patch.dict(os.environ,{'TRADING_DEEPSEEK_EFFORT':'invalid'}):
            with self.assertRaisesRegex(ValueError,'unsupported_deepseek_model'):
                ds.ask('fixture',model='deepseek-v4-pro')
            with self.assertRaisesRegex(ValueError,'unsupported_deepseek_effort'):
                ds.ask('fixture')
            op.assert_not_called()

    def test_explicit_effort_applies_to_short_classifications(self):
        for effort in ('low', 'high', 'max', 'bad'):
            opener = Mock()
            opener.open.return_value = fixtures.PassAContent.envelope('ok')
            with patch.dict(os.environ, {'TRADING_DEEPSEEK_PRIMARY_EFFORT': effort}), \
                 patch.object(ds, '_key', return_value='fixture'), patch.object(ds, 'deepseek_opener', return_value=opener):
                if effort == 'bad':
                    with self.assertRaisesRegex(ValueError, 'unsupported_deepseek_effort'):
                        ds.ask('fixture', thinking=False)
                    opener.open.assert_not_called()
                    continue
                ds.ask('fixture', thinking=False)
                body = json.loads(opener.open.call_args.args[0].data)
                self.assertEqual(body['thinking'], {'type':'enabled'})
                self.assertEqual(body['reasoning_effort'], effort)
                self.assertEqual(body['model'], 'deepseek-flash')
