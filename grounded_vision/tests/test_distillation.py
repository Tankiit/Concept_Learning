import numpy as np
from grounded_vision.reasoning.distillation import attribute_columns, augment, distillation_dataset

NAMES = ["beak:bill_color=black", "has_part(beak)", "tail:tail_shape=forked", "wing:wing_color=brown"]

def _X(n=12, seed=0):
    rng = np.random.RandomState(seed)
    return rng.choice([-1.0,0.0,1.0],size=(n,len(NAMES))).astype(np.float32)

def test_attribute_columns_skip_has_part():
    assert attribute_columns(NAMES).tolist() == [0,2,3]

def test_augment_shape_and_source_untouched():
    X = _X()
    X0 = X.copy()
    X_aug = augment(X,attribute_columns(NAMES),5,2,np.random.RandomState(0))
    assert X_aug.shape == (60,4)
    assert np.array_equal(X,X0)

def test_augment_never_touches_has_part():
    X=_X()
    X_aug = augment(X, attribute_columns(NAMES),5,2,np.random.RandomState(0))
    assert np.array_equal(X_aug[:, 1], np.repeat(X[:, 1],5))

def test_augment_stays_ternary():
    X = _X()
    X_aug = augment(X, attribute_columns(NAMES),5,2,np.random.RandomState(0))
    assert set(np.unique(X_aug)) <= {-1.0, 0.0, 1.0}

def test_distillation_dataset_real_rows_first():
    X = _X(40)
    y = np.arange(40)%3
    X_tr,y_tr, teacher = distillation_dataset(X,y,NAMES,{"n_augment":3, "teacher_n_estimators":5}, 1, 0)
    assert X_tr.shape == (160,4)
    assert np.array_equal(X_tr[:40], X) and np.array_equal(y_tr[:40], y)
    assert np.array_equal(y_tr[40:],teacher.predict(X_tr[40:]))

def test_augment_flip_count():
    X = _X(50)
    cols = attribute_columns(NAMES)
    X_rep = np.repeat(X,5,axis = 0)
    X_aug = augment(X,cols,5,2,np.random.RandomState(0))
    n_obs = (X_rep[:,cols]!=0).sum(axis=1)
    n_changed = (X_aug != X_rep).sum(axis=1)
    assert np.array_equal(X_aug == 0, X_rep == 0)
    assert np.all(n_changed[n_obs == 0] == 0)
    assert np.all((n_changed[n_obs > 0] >= 1) & (n_changed <= np.minimum(2,n_obs))[n_obs > 0])
    assert(n_changed == 2).any()
    augment(X,cols, 5, 1, np.random.RandomState(0))