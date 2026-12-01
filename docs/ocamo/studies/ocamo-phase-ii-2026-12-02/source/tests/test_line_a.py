import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from phase_ii.line_a.data import Track, LazyTrack
from phase_ii.line_a.descriptors import History, physical_descriptors, projection_derivatives
from phase_ii.line_a.evaluation import evaluate, paired_scenes
from phase_ii.line_a.responses import Response, project, signed_to_ac, tensor_objective, windows
from phase_ii.line_a.runner import synthetic, history_track
from phase_ii.line_a.training import train
from phase_ii.line_a.weight_space import max_margin, constrained_response, projected_descent


class Responses(unittest.TestCase):
    def test_projection_and_frame_mass(self):
        weights = project([1., 20, -10, 0, 59, 1], [4, 2])
        np.testing.assert_allclose(weights, [0, 4, 0, 0, 2, 0], atol=1e-12)
        np.testing.assert_allclose(project([1.] * 9, [1, 3, 5]), 1.)

    def test_signed_even_and_window_normalization(self):
        signed = np.array([[[.05, .01]], [[.02, -.01]], [[.06,.03]]])
        radius = np.array([.1])
        odd, even = signed_to_ac(signed,radius)
        response = Response(odd,even,np.array([1,2]),radius,np.ones(1),np.ones(1))
        w = np.array([1., 1.5, .5])
        q,z = response.evaluate(w,0,2)
        direct = (signed[:,0,:] * w[:,None]).sum(0) / 3
        np.testing.assert_allclose(z, 2*direct / radius**2)
        self.assertAlmostEqual(np.min(z), q[1]-2*abs(q[0])/.1)
        frame0,_ = response.evaluate(w,0,1)
        self.assertNotEqual(float(frame0[1]), float(q[1]))

    def test_r_gradient_and_equivalent_weight(self):
        response = Response(np.array([[0.],[0.],[1.]]),np.array([[1.],[1.],[2.]]),
                            np.array([3]),np.array([.1]),np.ones(1),np.ones(1))
        oracle = torch.ones(3,dtype=torch.float64)
        first = torch.tensor([0.,2.,1.],dtype=torch.float64)
        second = torch.tensor([.7,.7,1.6],dtype=torch.float64,requires_grad=True)
        fun = lambda w: tensor_objective("R",w,oracle,response,[(0,1,1.)])[0]
        self.assertAlmostEqual(float(fun(first)),0.)
        value = fun(second)
        value.backward()
        direction = torch.tensor([.1,.2,-.3])
        h = 1e-5
        fd = (float(fun(second.detach()+h*direction))-float(fun(second.detach()-h*direction)))/(2*h)
        self.assertAlmostEqual(fd, float(second.grad@direction.double()), places=8)

    def test_max_margin_and_frontier(self):
        self.assertEqual(synthetic()["status"],"SYNTHETIC-PASS")
        z = np.array([[0.,1.]])
        w, info = max_margin(z,np.array([2]),2)
        self.assertEqual(info["status"],"ACCEPTED")
        self.assertAlmostEqual(info["gamma"],2.)
        _, bad = constrained_response(z,z,np.ones(2),np.array([2]),2.5,w,60)
        self.assertEqual(bad["status"], "REJECTED")

    def test_joint_oracle_feasible_but_individual_optima_conflict(self):
        z = np.array([[1.,0.],[0.,1.]])
        y = np.ones(2)
        q = np.eye(2)
        _, jointly = constrained_response(q,z,y,np.array([2]),1.,y,100)
        self.assertEqual(jointly["status"],"ACCEPTED")
        _, jointly_impossible = constrained_response(q,z,y,np.array([2]),1.5,y,60)
        self.assertEqual(jointly_impossible["status"],"REJECTED")
        self.assertTrue(all(max_margin(z[j:j+1],np.array([2]),2)[1]["gamma"]==2 for j in range(2)))

    def test_projection_descent_budget(self):
        f = lambda w: (np.sum((w-[0,2])**2), 2*(w-[0,2]))
        w, values, stop = projected_descent(f,np.ones(2),np.array([2]),1e-8)
        np.testing.assert_allclose(w,[0,2],atol=1e-10)
        self.assertEqual(stop,"residual")
        self.assertGreater(len(values),1)

    def test_all_disjoint_windows_cover_forty(self):
        for stage in ("T1","T5","T10","T20","T40"):
            schedule = windows(stage)
            self.assertEqual([i for start,end,_ in schedule for i in range(start,end)],list(range(40)))
            self.assertAlmostEqual(sum(x[2] for x in schedule),1.)
        self.assertEqual(len(windows("Tmix")),44)

    def test_margin_smooth_approaches_minimum(self):
        response = Response(np.array([[1.,0.]]),np.ones((1,2)),np.ones(1,dtype=int),
                            np.ones(2)*.1,np.ones(2),np.ones(2))
        w = torch.ones(1)
        hard,_=tensor_objective("M",w,w,response,[(0,1,1.)])
        soft,_=tensor_objective("M",w,w,response,[(0,1,1.)],tau=.01)
        self.assertLess(abs(float(hard-soft)),.01*np.log(4)+1e-12)


class Descriptors(unittest.TestCase):
    def test_camera_right_derivatives_with_skew(self):
        p = np.array([.1,.2,2.3])
        k = np.array([[80.,4.,41.],[.5,88.,39.],[0.,.01,1.]])
        uv,j,h = projection_derivatives(p,k)
        d = np.array([.2,-.3,.41])
        fun=lambda t: (k@Rotation.from_rotvec(-t*d).apply(p))
        obs = lambda t: fun(t)[:2]/fun(t)[2]
        eps = 1e-4
        np.testing.assert_allclose(j@d,(obs(eps)-obs(-eps))/(2*eps), atol=3e-8)
        np.testing.assert_allclose(np.einsum("iab,a,b->i",h,d,d),(obs(eps)-2*uv+obs(-eps))/eps**2,atol=2e-6)

    def test_image_rotation_hessian_and_leakage(self):
        p=np.array([.1,.2,2.3])
        k=np.array([[80.,4.,41.],[.5,88.,39.],[0.,.01,1.]])
        e=np.column_stack((np.arange(11)+39, np.arange(11)*.1+42))
        source=dict(points_camera=np.vstack((p,-p)),intrinsics=k,image_edges=e,image_size=(100,100))
        rows=physical_descriptors(source)
        self.assertEqual(rows["visible"].tolist(),[True,False])
        with self.assertRaises(ValueError):
            physical_descriptors(dict(source, oracle_weights=np.ones(2)))
        native = rows["XJ"][0]
        h = np.zeros((3,3))
        h[np.triu_indices(3)]=native[-6:]
        h=h+h.T-np.diag(h.diagonal())
        uv,_,_=projection_derivatives(p,k)
        closest=np.argsort(np.linalg.norm(uv-e,axis=1))[:10]
        d=np.array([.2,-.3,.41])
        def value(t):
            q,_,_=projection_derivatives(Rotation.from_rotvec(-t*d).apply(p),k)
            return -np.exp(-np.square(q-e[closest]).sum(1)/162).sum()
        eps=1e-4
        self.assertAlmostEqual(d@h@d,(value(eps)-2*value(0)+value(-eps))/eps**2,places=5)

    def test_history_is_strictly_prior_and_resets(self):
        h=History("H5",2)
        np.testing.assert_equal(h.prior("scene",0,[0,0,0]),[0,0])
        h.complete("scene",0,[0,0,0],[3,4])
        with self.assertRaises(ValueError):
            h.prior("scene",0,[0,0,0])
        np.testing.assert_equal(h.prior("scene",1,[0,0,0]),[3,4])
        np.testing.assert_equal(h.prior("scene",1,[1,0,0]),[0,0])
        h.complete("scene",1,[1,0,0],[8,9])
        np.testing.assert_equal(h.prior("next",0,[1,0,0]),[0,0])


class Runner(unittest.TestCase):
    def test_zero_not_success_and_scene_bootstrap(self):
        zeros=np.zeros((80,1))
        response=Response(zeros,zeros,np.full(40,2),np.array([.1]),np.ones(1),np.ones(1))
        report=evaluate(response,np.ones(80),np.ones(80),1e-7)
        self.assertEqual(report["T40"]["correct"],0.)
        self.assertEqual(report["T40"]["unresolved"],1.)
        check=paired_scenes({"a":[2,3],"b":[1]},{"a":[1,2],"b":[0]},lambda x:x)
        self.assertEqual(check["ci95"],[1,1])

    def test_bounded_epoch_restart_and_immutable_configuration(self):
        class Predictor(torch.nn.Module):
            def __init__(self, arch, dimension):
                super().__init__()
                self.layer = torch.nn.Linear(dimension,1)
            def forward(self, x, counts):
                return torch.softmax(self.layer(x).reshape(40,2),dim=1).ravel().double()*2
        first=np.tile(np.array([-.5,.5]),40)[:,None]
        counts=np.full(40,2)
        response=Response(first,np.ones_like(first),counts,np.array([.1]),np.ones(1),np.ones(1))
        def track(scene,partition):
            t=Track(scene,"CAM_FRONT","mock",partition,tuple(range(40)),tuple([[0,1]]*40),response,
                    np.tile([.6,1.4],40),first,{}).verify()
            return LazyTrack(scene,t.camera,t.condition,partition,lambda:t)
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            path=Path(folder)/"synthetic-model.pt"
            args=([track("training","train")],[track("validation","validation")],SimpleNamespace(Predictor=Predictor),
                  {"X0":([0],[1])},"R","X0","Tmix",dict(epochs=1,signed_tolerance=1e-7),path)
            report=train(*args,"test-identity")
            self.assertEqual(len(report["history"]),1)
            self.assertEqual(train(*args,"test-identity")["checkpoint_sha256"],report["checkpoint_sha256"])
            with self.assertRaises(ValueError):
                train(*args,"different-identity")


if __name__=="__main__":
    unittest.main()
