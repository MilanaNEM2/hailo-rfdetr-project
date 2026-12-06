import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('guard',Path(__file__).resolve().parents[1]/'scripts/guarded_run.py')
guard=importlib.util.module_from_spec(spec);spec.loader.exec_module(guard)


class ThermalGuardTests(unittest.TestCase):
    def sample(self,**changes):
        return dict(cpu_c=40,npu0_c=38,npu1_c=39,throttled=0,**changes)

    def test_idle_fan_is_not_temperature_fault(self):
        self.assertIsNone(guard.stop_reason(self.sample()))

    def test_each_temperature_channel_stops_at_limit(self):
        for key in ['cpu_c','npu0_c','npu1_c']:
            s=self.sample();s[key]=65
            self.assertIsNotNone(guard.stop_reason(s))

    def test_missing_and_invalid_sensor_fail_closed(self):
        for value in [None,float('nan'),float('inf'),200]:
            s=self.sample();s['npu0_c']=value
            self.assertIn('invalid_sensor',guard.stop_reason(s))

    def test_current_undervoltage_stops_but_history_is_recordable(self):
        s=self.sample();s['throttled']=1
        self.assertEqual('current_power_or_throttling_flag',guard.stop_reason(s))
        s['throttled']=1<<16
        self.assertIsNone(guard.stop_reason(s))


if __name__=='__main__':unittest.main()
