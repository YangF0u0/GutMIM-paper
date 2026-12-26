"""Check CLI argument flow without loading models or running experiments."""
import contextlib
import io
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run import TASKS,build_parser
from check_inputs import build_parser as input_parser,required
from common.options import OPTIONS,resolve_options

class ParameterTests(unittest.TestCase):
    def parse(self,name,*flags):
        values=[name,*flags]
        return build_parser(values).parse_args(values)

    def module(self,name,**members):
        module=types.ModuleType(name)
        for key,value in members.items():setattr(module,key,value)
        return patch.dict(sys.modules,{name:module})

    def test_all_tasks_and_input_checker_share_defaults(self):
        for task in TASKS:
            with self.subTest(task=task):
                args=self.parse(task)
                other=input_parser(['--task',task]).parse_args(['--task',task])
                self.assertEqual(resolve_options(task,args),resolve_options(task,other))
                self.assertFalse(hasattr(args,'config'))
                with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                    build_parser([task]).parse_args([task,'--config','extra.json'])

    def test_every_exposed_parameter_reaches_its_task_settings(self):
        for task in TASKS:
            for flag,keys,default in OPTIONS[task]:
                with self.subTest(task=task,flag=flag):
                    if flag=='device':value='cpu'
                    elif flag=='analysis-samples':value=2
                    elif isinstance(default,list):value=[type(default[0])(2)] if not isinstance(default[0],str) else ['example']
                    elif isinstance(default,int):value=default+1
                    elif isinstance(default,float):value=default+0.1
                    else:value='inputs/example'
                    argv=['--'+flag,*map(str,value if isinstance(value,list) else [value])]
                    cfg=resolve_options(task,self.parse(task,*argv))
                    for key in keys:cfg=cfg[key]
                    self.assertEqual(cfg,value)

    def test_generic_task_settings_use_parameters(self):
        from common.experiment import settings
        args=self.parse('metabolite_prediction','--cohort-dir','inputs/prism','--epochs','2',
                        '--learning-rate','0.003','--weight-decay','0.02','--seed','7')
        cfg=settings('metabolite_prediction',args)
        self.assertEqual((cfg['data_root'],cfg['epochs'],cfg['learning_rate'],cfg['weight_decay'],cfg['seed']),
                         ('inputs/prism',2,0.003,0.02,7))
        self.assertEqual(cfg['mode'],'regression')

    def test_multilabel_training_dispatch(self):
        from tasks.disease_classification import pipeline
        train=Mock()
        name='tasks.disease_classification._impl.training'
        args=self.parse('disease_classification','--epochs','2','--lora-rank','4','--device','cpu',
                        '--seed','42','--prepared-inputs','inputs/prepared.pt','--split-manifest','inputs/folds.json')
        with self.module(name,main=train):pipeline.run(args)
        cfg=train.call_args.args[0]
        self.assertEqual(cfg['training']['epochs'],2);self.assertEqual(cfg['training']['lora_rank'],4)
        self.assertEqual(cfg['training']['device'],'cpu')
        self.assertEqual(cfg['prepared_inputs'],'inputs/prepared.pt')

    def test_single_label_training_dispatch(self):
        from tasks.disease_classification import pipeline
        train=Mock()
        name='tasks.disease_classification._impl.single_label'
        args=self.parse('disease_classification','--label-mode','single','--seed','42','--epochs','2')
        rows=[dict(method='GutMIM-FT',seed='42')]
        with self.module(name,run_task=train),patch.object(pipeline,'read_tsv',return_value=rows):pipeline.run(args)
        self.assertEqual(train.call_args.kwargs['config_values']['training']['epochs'],2)

    def test_prepare_checks_only_selected_label_mode(self):
        from tasks.disease_classification import pipeline
        with tempfile.TemporaryDirectory() as directory:
            files=[Path(directory)/name for name in ('prepared.pt','folds.json')]
            for file in files:file.touch()
            args=self.parse('disease_classification','--prepared-inputs',str(files[0]),'--split-manifest',str(files[1]))
            pipeline.prepare(args)

    def test_keystoneness_training_dispatch(self):
        from tasks.keystoneness import pipeline
        train=Mock();score=Mock()
        args=self.parse('keystoneness','--epochs','2','--batch-size','3','--learning-rate','0.002','--device','cpu')
        with tempfile.TemporaryDirectory() as directory,patch.object(pipeline,'output_root',return_value=Path(directory)), \
             self.module('tasks.keystoneness._impl.training',main=train), \
             self.module('tasks.keystoneness._impl.scoring',main=score):
            pipeline.run(args)
        cfg=train.call_args.args[0]
        self.assertEqual((cfg['epochs'],cfg['batch_size'],cfg['learning_rate'],cfg['device']),(2,3,0.002,'cpu'))
        score.assert_called_once()

    def test_keystoneness_prepare_dispatch(self):
        from tasks.keystoneness import pipeline
        received=[]
        def prepare():received.extend(sys.argv[1:])
        args=self.parse('keystoneness','--abundance','inputs/matrix.csv','--patient-column','Patient')
        with self.module('tasks.keystoneness._impl.prepare_impl',main=prepare):pipeline.prepare(args)
        self.assertTrue(received[received.index('--abundance')+1].endswith('inputs/matrix.csv'))
        self.assertEqual(received[received.index('--patient-column')+1],'Patient')

    def test_input_checker_uses_selected_transfer_mode_and_label_mode(self):
        cfg=resolve_options('disease_transfer',self.parse('disease_transfer','--cohort-source','inputs/transfer'))
        self.assertEqual(required('disease_transfer',cfg,'cohort'),
                         ['inputs/transfer/runs/prepared_inputs.pt','inputs/transfer/tables/process/split_manifest.json'])
        cfg=resolve_options('disease_classification');cfg['label_mode']='single'
        self.assertEqual(len(required('disease_classification',cfg)),3)

if __name__=='__main__':unittest.main()
