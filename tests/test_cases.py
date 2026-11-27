

def test_comparison_nan_infinity_and_signed_zero():
    import numpy as np
    from tir_mlir_checker.cases import Comparison, compare

    a = np.array([0., np.inf, np.nan], np.float32)
    b = np.array([-0., np.inf, np.nan], np.float32)
    assert not compare(a, b, Comparison())["match"]
    assert not compare(a, b, Comparison(mode="tolerance", equal_nan=True))["match"]
    assert compare(a, b, Comparison(mode="tolerance", equal_nan=True, signed_zero_equal=True))["match"]
    assert not compare(np.array([np.inf]), np.array([-np.inf]), Comparison(mode="tolerance"))["match"]


def test_per_output_comparison_contract():
    import numpy as np
    from tir_mlir_checker.cases import Comparison, TestCase, compare, validate_case

    arrays = tuple(np.zeros(1, np.float32) for _ in range(3))
    case = TestCase("dual", arrays, (1, 2), (arrays[1], arrays[2]),
                    output_comparisons={2: Comparison("tolerance", atol=.01)})
    validate_case(case)
    difference = np.array([.001], np.float32)
    assert not compare(difference, arrays[1], case.comparison)["match"]
    assert compare(difference, arrays[2], case.output_comparisons[2])["match"]
