# Are two runs bit-identical? Compares the saved curves, counts, training returns, visitation and the
# eigenvalues of every option update. Used to check neo_ablation.py against the authors' loop and neo_fixes.py.
#
# python check_identical.py A.pkl B.pkl [A2.pkl B2.pkl ...]       exit code 1 if any pair differs
import sys
import pickle
import numpy as np

KEYS = ['eval_returns', 'node_counts', 'edge_counts', 'training_returns', 'visitation']


def same(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return x.shape == y.shape and np.array_equal(x, y)


def compare(a, b):
    with open(a, 'rb') as fa, open(b, 'rb') as fb:
        A, B = pickle.load(fa), pickle.load(fb)
    res = {k: same(A[k], B[k]) for k in KEYS}
    res['eigenvalues'] = len(A['info']) == len(B['info']) and all(
        same(x[0], y[0]) for x, y in zip(A['info'], B['info']))
    return res


def main():
    pairs = list(zip(sys.argv[1::2], sys.argv[2::2]))
    if not pairs or len(sys.argv[1:]) % 2:
        sys.exit(__doc__ or 'usage: check_identical.py A.pkl B.pkl [...]')
    all_ok = True
    for a, b in pairs:
        res = compare(a, b)
        ok = all(res.values())
        all_ok &= ok
        diff = '' if ok else '  differs in: ' + ', '.join(k for k, v in res.items() if not v)
        print(f"{'IDENTICAL' if ok else 'DIFFERENT'}  {a}  vs  {b}{diff}")
    sys.exit(0 if all_ok else 1)


if __name__ == '__main__':
    main()
