"""Readable UI, real-loader preview and storage tests on procedural CT fixtures."""

from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'artifacts/matplotlib_test_cache'))
import matplotlib
matplotlib.use('Agg')
sys.path.insert(0,str(ROOT/'src'))
from rsvt.training.notebook import NotebookSession
from rsvt.data.dataset import CTVolumeDataset
import test_f04_training as fixtures
from test_proposed_real_training import tiny_config


class ReadableSessionTests(unittest.TestCase):
    def setUp(self):
        self.fixture=fixtures.Phase4Integration(); self.fixture.setUp()
        self.root=self.fixture.root; self.f03=self.fixture.f03
        self.project=self.root/'project'; self.project.mkdir()
        self.config=tiny_config()
        document=json.loads((self.f03/'manifest.draft.json').read_text())
        self.config['data'].update(expected_assignment_sha256=document['assignments_sha256'],shape_zyx=[32]*3)
        self.config['model'].update(sequence_cap=24)
    def tearDown(self): self.fixture.tearDown()
    def session(self,**extra):
        return NotebookSession(self.project,ROOT,epochs=3,learning_rate=1e-4,patience=10,
            configuration=self.config,f03_path=self.f03,enforce_drive=False,display_enabled=False,**extra)

    def test_previews_use_real_loader_only_train_and_save_verified_figures(self):
        session=self.session(); observed=[]; original=CTVolumeDataset.__getitem__
        def tracked(dataset,index):
            observed.append(dataset.rows[index]['split']); return original(dataset,index)
        with patch('rsvt.training.notebook.CTVolumeDataset.__getitem__',tracked):
            previews=session.show_previews()
        self.assertEqual(len(previews),4); self.assertEqual(set(observed),{'train'})
        self.assertEqual({p['label'] for p in previews},{'TB','TM','FB','FM'})
        self.assertTrue((session.assets/'dataset_preview.png').is_file())
        receipt=session.verify_saved()
        self.assertEqual(receipt['files']['figures/dataset_preview.png']['sha256'],
                         hashlib.sha256((session.assets/'dataset_preview.png').read_bytes()).hexdigest())

    def test_two_image_preview_and_no_fake_metrics_before_training(self):
        session=self.session(preview_images=2)
        self.assertEqual(len(session.show_previews()),2)
        self.assertEqual(session.show_history(),[]); self.assertIsNone(session.show_results())
        self.assertFalse((session.root/'results_overview.json').exists())

    def test_cpu_block_is_saved_without_starting_training(self):
        session=self.session(); session.config['training']['device']='cuda'
        with patch('torch.cuda.is_available',return_value=False),patch('rsvt.training.notebook.run_proposed') as train:
            with self.assertRaisesRegex(RuntimeError,'GPU not detected'): session.train()
            train.assert_not_called()
        self.assertEqual(json.loads((session.root/'status.json').read_text())['status'],'blocked_no_gpu')

    def test_training_reports_same_checkpoint_and_reserves_test_and_resumes(self):
        session=self.session(); session.show_dataset(); session.show_configuration(); session.show_model()
        result=session.train(); self.assertTrue(result['training_finished'])
        session.show_results(); receipt=session.verify_saved()
        self.assertTrue((session.assets/'learning_curves.png').is_file())
        self.assertTrue((session.assets/'validation_confusion_matrix.png').is_file())
        overview=json.loads((session.root/'results_overview.json').read_text())
        self.assertEqual(overview['checkpoint_epoch'],3)
        self.assertEqual(overview['test']['images_opened'],0)
        self.assertEqual(overview['test']['status'],'not_evaluated_reserved')
        epoch=json.loads((session.training_dir/'epoch_003.json').read_text())
        self.assertEqual(overview['train'],epoch['training_metrics_hard'])
        resumed=self.session(resume_session=str(session.root))
        with patch('rsvt.training.notebook.run_proposed',side_effect=AssertionError('must not retrain')):
            self.assertTrue(resumed.train()['training_finished'])
        with patch('rsvt.training.notebook._json',side_effect=OSError('Drive failed')):
            with self.assertRaises(OSError): resumed.verify_saved()

    def test_resume_rejects_changed_configuration(self):
        session=self.session(); self.config['training']['dropout_unrelated']='invalid example'
        with self.assertRaisesRegex(ValueError,'Resume requires'):
            self.session(resume_session=str(session.root))

    def test_manifest_checksum_failure_blocks_previews(self):
        path=self.f03/'manifest.draft.json'; path.write_bytes(path.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'pinned receipt'): self.session()


class NotebookSourceTests(unittest.TestCase):
    @unittest.skipUnless((ROOT/'.git').exists(),'needs a git checkout to clone from')
    def test_code_cell_continues_the_latest_unfinished_run_with_its_commit(self):
        import subprocess, tempfile
        doc=json.loads((ROOT/'notebooks/01_RSVT_TRAINING.ipynb').read_text(encoding='utf-8'))
        cell=next(''.join(c['source']) for c in doc['cells'] if c.get('id')=='code')
        head=subprocess.run(['git','-C',str(ROOT),'rev-parse','HEAD'],capture_output=True,text=True,check=True).stdout.strip()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp=Path(tmp); runs=tmp/'project/outputs/rsvt_training'
            def run(name,*,trained,finished,commit='0'*40):
                folder=runs/name; (folder/'training').mkdir(parents=True)
                (folder/'notebook_session.json').write_text(json.dumps({'code_commit':commit}),encoding='utf-8')
                if trained:(folder/'training/last.pt').write_bytes(b'x')
                if finished:(folder/'training/summary.json').write_text('{}',encoding='utf-8')
                return folder
            unfinished=run('c2f_20980101T000000_000000Z',trained=True,finished=False,commit=head)
            run('c2f_20990101T000000_000000Z',trained=True,finished=True)   # finished: never resumed
            run('c2f_20990201T000000_000000Z',trained=False,finished=False) # data-only run: nothing to resume
            source=cell.replace('Path("/content/rsvt-code")',f'Path(r"{tmp/"code"}")')
            before=list(sys.path)
            try:
                # A crop-check run never continues a training run; it starts its own folder.
                for setting,run_kind,expected in (('auto','train',str(unfinished)),('auto','crop_check',''),('','train','')):
                    scope={'PROJECT':str(tmp/'project'),'REPOSITORY':str(ROOT),'CODE_REF':'main','RESUME_SESSION':setting,
                           'RUN':run_kind}
                    with patch('sys.stdout'):
                        exec(compile(source,'code-cell','exec'),scope)
                    self.assertEqual(scope['RESUME_FOLDER'],expected)
                    self.assertEqual(len(scope['RSVT_COMMIT']),40)
                    if expected:self.assertEqual(scope['RSVT_COMMIT'],head)
                # An interrupted comparison pins its code without resuming the training session.
                folder=runs/'c2f_comparison'/'authors_comparison'
                (folder/'checkpoints').mkdir(parents=True)
                (folder/'checkpoints'/'chunk.json').write_text('{}',encoding='utf-8')
                (folder/'attempt.json').write_text(json.dumps({'code_commit':head}),encoding='utf-8')
                scope={'PROJECT':str(tmp/'project'),'REPOSITORY':str(ROOT),'CODE_REF':'missing-ref',
                       'RESUME_SESSION':'auto','RUN':'authors_comparison'}
                with patch('sys.stdout'):
                    exec(compile(source,'code-cell','exec'),scope)
                self.assertEqual(scope['RSVT_COMMIT'],head)
                self.assertFalse(scope['RESUME_FOLDER'])
            finally:
                sys.path[:]=before


    def test_first_cell_opens_this_notebook_in_colab(self):
        doc=json.loads((ROOT/'notebooks/01_RSVT_TRAINING.ipynb').read_text(encoding='utf-8'))
        first=doc['cells'][0]
        self.assertEqual((first['cell_type'],first['id']),('markdown','colab-link'))
        self.assertIn('href="https://colab.research.google.com/github/Richmiz/Risk-Aware-Sparse-Volumetric-Transformer-'
                      'for-Tampered-Lung-CT-Detection/blob/main/notebooks/01_RSVT_TRAINING.ipynb"',''.join(first['source']))
        self.assertTrue(doc['metadata']['colab']['include_colab_link'])

    def test_run_setting_chooses_the_crop_check_or_training(self):
        doc=json.loads((ROOT/'notebooks/01_RSVT_TRAINING.ipynb').read_text(encoding='utf-8'))
        code=[(c['id'],''.join(c['source'])) for c in doc['cells'] if c['cell_type']=='code']
        names=[name for name,_ in code]
        self.assertEqual(names[names.index('crop_check')+1],'training')  # the check comes before training
        cells=dict(code)
        # 30 Nov (late): after run 4, the dense baselines on the same patients; 1 Dec: they are trained, so
        # BASELINES = [] compares them again without training, and the default was the frozen test run; 16 Dec: the
        # test was scored on 3 Dec, so the default is the post hoc comparison with the M3Dsynth paper's detectors
        self.assertIn('RUN = "authors_comparison"',cells['settings'])
        self.assertIn('BASELINES = []',cells['settings'])
        self.assertIn('session.show_test_status()',cells['test'])
        self.assertIn('baselines=BASELINES',cells['session'])
        self.assertIn('CROP_WEIGHTS = "auto"',cells['settings'])
        self.assertIn('crop_weights=CROP_WEIGHTS',cells['session'])
        self.assertIn('SCAN_MODEL = "auto"',cells['settings'])
        self.assertIn('scan_model=SCAN_MODEL',cells['session'])
        self.assertIn('FINE_INIT = "auto"',cells['settings'])  # training still starts from the passed pretraining check
        self.assertIn('fine_init=FINE_INIT',cells['session'])
        self.assertIn('run=RUN',cells['session'])
        self.assertIn('RECHECK_DATASET = False',cells['settings'])  # 27 Nov: skip the hour-long full dataset read-back
        self.assertIn('recheck_dataset=RECHECK_DATASET',cells['session'])
        self.assertIn('session.run_check()',cells['crop_check'])
        titles=[''.join(c['source']).splitlines()[0] for c in doc['cells'] if c['id'].endswith('-description')]
        self.assertEqual([int(t.split('.')[0].removeprefix('## ')) for t in titles],list(range(1,len(titles)+1)))

    def test_runtime_is_released_only_after_the_save_check(self):
        doc=json.loads((ROOT/'notebooks/01_RSVT_TRAINING.ipynb').read_text(encoding='utf-8'))
        code=[(c['id'],''.join(c['source'])) for c in doc['cells'] if c['cell_type']=='code']
        self.assertEqual([name for name,_ in code[-2:]],['saved','shutdown'])  # release follows the Drive readback
        self.assertIn('SHUTDOWN_WHEN_DONE = True',dict(code)['settings'])
        release=dict(code)['shutdown']
        self.assertIn('if SHUTDOWN_WHEN_DONE:',release); self.assertIn('runtime.unassign()',release)
        # 30 Nov: wait for Drive's uploads before releasing (run 3's final files were lost without this)
        self.assertLess(release.index('drive.flush_and_unmount()'),release.index('runtime.unassign()'))
        printed=[]
        with patch('builtins.print',lambda *a,**k:printed.append(' '.join(map(str,a)))):
            exec(compile(release,'shutdown','exec'),{'SHUTDOWN_WHEN_DONE':True})  # outside Colab: no release, no error
        self.assertEqual(printed,['Not running in Colab; nothing to release.'])

    def test_training_notebook_clones_the_public_repository_without_credentials(self):
        doc=json.loads((ROOT/'notebooks/01_RSVT_TRAINING.ipynb').read_text(encoding='utf-8'))
        code={c['id']:''.join(c['source']) for c in doc['cells'] if c['cell_type']=='code'}
        self.assertIn('CODE_REF = "main"',code['settings'])
        self.assertIn('github.com/Richmiz/',code['settings'])
        self.assertIn('GIT_TERMINAL_PROMPT="0"',code['code'])  # a failed clone errors instead of waiting for a login
        self.assertIn('code_commit=RSVT_COMMIT',code['session'])
        text=''.join(''.join(c['source']) for c in doc['cells'])
        for retired in ('GITHUB_TOKEN','userdata','extraHeader','token','RSVT_NOTEBOOK_RUNTIME','release_2026','runpy'):
            self.assertNotIn(retired,text)

    def test_two_notebooks_have_no_embedded_archives_and_explain_every_code_cell(self):
        paths=list((ROOT/'notebooks').glob('*.ipynb'))
        expected={'01_RSVT_TRAINING.ipynb'}
        # The review notebook is local-only; a working copy with its frozen backend must keep it.
        if (ROOT/'scripts/notebook_support/annotation_review_runtime.py').is_file():
            expected.add('02_ANNOTATION_REVIEW.ipynb')
        self.assertEqual({p.name for p in paths},expected)
        for path in paths:
            doc=json.loads(path.read_text(encoding='utf-8'))
            for i,cell in enumerate(doc['cells']):
                source=''.join(cell['source'])
                self.assertNotIn('PACKAGE_BYTES',source); self.assertNotIn('EMBEDDED_PACKAGE',source)
                if cell['cell_type']=='code':
                    self.assertEqual(doc['cells'][i-1]['cell_type'],'markdown')
                    self.assertLess(len(source),3000)
                    compile(source,str(path),'exec')
            self.assertLess(path.stat().st_size,30000)


if __name__=='__main__': unittest.main()
