"""Тесты методов факторизации. Запуск: `pytest` или `python -m unittest`."""
import random
import unittest
from math import gcd, isqrt

from factorization import (_gf2_dependencies, _relation, _sqrt_mod_prime, dixon, factorize, fermat_method,
                           find_factor, is_probable_prime, lucas_v, perfect_power,
                           pollard_p_minus_1, pollard_rho, primes_up_to, quadratic_sieve,
                           sieve_smooth, trial_division, williams_p_plus_1)


# ---------------- независимые вспомогательные функции ----------------

def is_prime(n):
    return n > 1 and all(n % d for d in range(2, isqrt(n) + 1))


def smallest_prime_factor(n):
    return next(d for d in range(2, n + 1) if n % d == 0)


def random_prime(bits, rnd):
    while True:
        p = rnd.getrandbits(bits) | (1 << (bits - 1)) | 1
        if is_probable_prime(p):
            return p


def semiprime(bits, rnd):
    """Произведение двух различных простых по bits/2 бит."""
    p = random_prime(bits // 2, rnd)
    q = random_prime(bits // 2, rnd)
    while q == p:
        q = random_prime(bits // 2, rnd)
    return p * q, p, q


def power_smooth(bits, B, rnd):
    """Число, у которого каждая степень простого q^e <= B (p - 1 | M для M из метода)."""
    n, small = 1, primes_up_to(B)
    while n.bit_length() < bits:
        q, e = rnd.choice(small), rnd.randint(1, 4)
        if q ** e <= B and n % q:
            n *= q ** e
    return n


def is_smooth(n, B=5000):
    for q in primes_up_to(B):
        while n % q == 0:
            n //= q
    return n == 1


def prime_with_smooth(bits, B, kind, rnd):
    """Простое p: kind='m' - p-1 степенно-гладкое, а p+1 нет; 'p' - наоборот."""
    while True:
        s = power_smooth(bits, B, rnd)
        p = s + 1 if kind == "m" else s - 1
        other = p + 1 if kind == "m" else p - 1
        if p > 3 and is_probable_prime(p) and not is_smooth(other):
            return p


def prime_without_smooth(bits, rnd):
    q = random_prime(bits, rnd)
    while is_smooth(q - 1) or is_smooth(q + 1):
        q = random_prime(bits, rnd)
    return q


def assert_divisor(tc, N, d):
    tc.assertIsNotNone(d, f"делитель числа {N} не найден")
    tc.assertTrue(1 < d < N and N % d == 0, (N, d))


class TestHelpers(unittest.TestCase):
    def test_primes_up_to(self):
        for n in (0, 1, 2, 3, 100, 1000):
            self.assertEqual(primes_up_to(n), [p for p in range(2, n + 1) if is_prime(p)])

    def test_is_probable_prime(self):
        for n in range(-3, 3000):
            self.assertEqual(is_probable_prime(n), is_prime(n))
        self.assertTrue(is_probable_prime(2**127 - 1))
        self.assertFalse(is_probable_prime(561))

    def test_perfect_power(self):
        self.assertEqual(perfect_power(3**7), (3, 7))
        self.assertEqual(perfect_power(1001**2), (1001, 2))
        self.assertEqual(perfect_power(2**64), (2, 64))
        for n in (2, 6, 1001 * 1003, 10007):
            self.assertIsNone(perfect_power(n))

    def test_sqrt_mod_prime(self):
        for p in (3, 5, 7, 13, 17, 101, 1009):
            for a in range(p):
                if any((x * x - a) % p == 0 for x in range(p)):
                    r = _sqrt_mod_prime(a, p)
                    self.assertEqual((r * r - a) % p, 0)

    def test_gf2_dependencies(self):
        rnd = random.Random(1)
        for _ in range(100):
            masks = [rnd.getrandbits(8) for _ in range(rnd.randint(1, 14))]
            deps = _gf2_dependencies(masks)
            for comb in deps:
                acc = 0
                for j, m in enumerate(masks):
                    if comb >> j & 1:
                        acc ^= m
                self.assertEqual(acc, 0)
                self.assertNotEqual(comb, 0)
            # число зависимостей = число строк - ранг <= число строк - ранг (максимально)
            rank = len(masks) - len(deps)
            self.assertLessEqual(rank, 8)

    def test_lucas_v(self):
        # P = 3: V_k(3) = L_{2k} - числа Люка 2, 1, 3, 4, 7, 11, ... с чётными номерами
        lucas = [2, 1]
        for _ in range(130):
            lucas.append(lucas[-1] + lucas[-2])
        for k in range(60):
            self.assertEqual(lucas_v(k, 3, 10**40), lucas[2 * k])
        self.assertEqual([lucas_v(k, 1, 10**9) % 10**9 for k in range(6)],      # Q = 1, P = 1: 2, 1, -1, -2, -1, 1
                         [2, 1, 10**9 - 1, 10**9 - 2, 10**9 - 1, 1])
        rnd = random.Random(2)
        for _ in range(200):
            N, P, k = rnd.randrange(5, 10**9), rnd.randrange(3, 10**6), rnd.randrange(1, 500)
            a, b = 2, P % N
            for _ in range(k):                          # прямое вычисление по рекуррентности
                a, b = b, (P * b - a) % N
            self.assertEqual(lucas_v(k, P, N), a)
        # V_m(V_n(P)) = V_mn(P)
        N = 1000003 * 999983
        for m, n in ((3, 7), (12, 5), (64, 9)):
            self.assertEqual(lucas_v(m, lucas_v(n, 12345, N), N), lucas_v(m * n, 12345, N))


class TestTrialDivision(unittest.TestCase):
    def test_smallest_prime_factor_all_variants(self):
        for r in (0, 1, 2, 3, 4, 6):
            for N in range(2, 3000):
                expected = None if is_prime(N) else smallest_prime_factor(N)
                self.assertEqual(trial_division(N, r), expected, (N, r))

    def test_division_counts(self):
        info = {}
        trial_division(104729, 0, info)                 # простое: делим на 2..[sqrt(N)] = 323
        self.assertEqual(info["divisions"], 322)
        counts = []
        for r in (0, 1, 2, 3, 4):
            trial_division(104729, r, info)
            counts.append(info["divisions"])
        self.assertEqual(counts, sorted(counts, reverse=True))       # больше r - меньше делений
        # sqrt(N) * phi(d)/d для d = 30: 323 * 8/30 ~ 86 (+ r первых простых)
        trial_division(104729, 3, info)
        self.assertLessEqual(info["divisions"], 3 + 323 * 8 // 30 + 8)

    def test_large_semiprime(self):
        N = 1000003 * 1000033
        for r in (0, 4):
            self.assertEqual(trial_division(N, r), 1000003)

    def test_invalid(self):
        for N in (-5, 0, 1):
            with self.assertRaises(ValueError):
                trial_division(N)


class TestPollardRho(unittest.TestCase):
    def test_semiprimes(self):
        rnd = random.Random(3)
        for bits in (20, 32, 40, 48, 56):
            for _ in range(5):
                N, p, q = semiprime(bits, rnd)
                assert_divisor(self, N, pollard_rho(N, rng=rnd))

    def test_all_small_composites(self):
        rnd = random.Random(4)
        for N in range(4, 600):
            if not is_prime(N):
                assert_divisor(self, N, pollard_rho(N, rng=rnd, max_restarts=60))

    def test_finds_small_factor_of_large_number(self):
        """Замечание из методички: ρ-метод находит небольшие делители очень больших чисел."""
        rnd = random.Random(5)
        N = 1000003 * random_prime(120, rnd)
        d = pollard_rho(N, rng=rnd)
        self.assertEqual(d, 1000003)

    def test_prime_returns_none(self):
        self.assertIsNone(pollard_rho(10007, rng=random.Random(1), max_restarts=3))

    def test_follows_the_algorithm_from_the_slides(self):
        """Шаг 4: при 2^h <= i < 2^(h+1) берётся d = (x_i - x_k, N), k = 2^h - 1."""
        N = 1000003 * 1000033
        compared = 0
        for seed in range(40):
            ref = random.Random(seed)
            c, x = ref.randrange(1, N - 1), ref.randrange(N)       # как в первой попытке
            xs = [x]
            expected = None
            for i in range(1, 5000):
                xs.append((xs[-1] ** 2 + c) % N)
                h = i.bit_length() - 1
                d = gcd(xs[i] - xs[2 ** h - 1], N)
                if d > 1:
                    expected = (i, d)
                    break
            if expected is None or expected[1] == N:
                continue
            info = {}
            self.assertEqual(pollard_rho(N, rng=random.Random(seed), info=info), expected[1])
            self.assertEqual(info["iterations"], expected[0])
            compared += 1
        self.assertGreaterEqual(compared, 20)

    def test_even(self):
        self.assertEqual(pollard_rho(10**6), 2)

    def test_T1_formula_and_info(self):
        info = {}
        N = 1000003 * 1000033
        pollard_rho(N, eps=0.01, rng=random.Random(6), info=info)
        expected = 4 * int((2 * N ** 0.5 * 4.60517) ** 0.5) + 1      # T1 = 4[sqrt(2 sqrt(N) ln(1/eps))] + 1
        self.assertAlmostEqual(info["T1"], expected, delta=5)
        self.assertGreaterEqual(info["iterations"], 1)

    def test_success_probability(self):
        """Вероятность найти делитель не меньше 1 - eps (одна попытка)."""
        rnd = random.Random(7)
        ok = 0
        for _ in range(100):
            N, _, _ = semiprime(36, rnd)
            if pollard_rho(N, eps=0.05, rng=rnd, max_restarts=1) is not None:
                ok += 1
        self.assertGreaterEqual(ok, 90)

    def test_reproducible(self):
        N = 1000003 * 1000033
        i1, i2 = {}, {}
        self.assertEqual(pollard_rho(N, rng=random.Random(8), info=i1),
                         pollard_rho(N, rng=random.Random(8), info=i2))
        self.assertEqual(i1, i2)

    def test_invalid(self):
        for N in (-1, 0, 1, 3):
            with self.assertRaises(ValueError):
                pollard_rho(N)


class TestPMinus1(unittest.TestCase):
    B = 300

    def test_smooth_p_minus_1(self):
        rnd = random.Random(9)
        for _ in range(8):
            p = prime_with_smooth(56, self.B, "m", rnd)
            q = prime_without_smooth(56, rnd)
            info = {}
            self.assertEqual(pollard_p_minus_1(p * q, B=self.B, info=info), p)
            self.assertIn("prime_steps", info)

    def test_fails_when_p_minus_1_not_smooth(self):
        rnd = random.Random(10)
        for _ in range(6):
            p = prime_with_smooth(56, self.B, "p", rnd)             # p + 1 гладкое, p - 1 нет
            q = prime_without_smooth(56, rnd)
            self.assertIsNone(pollard_p_minus_1(p * q, B=self.B))

    def test_bound_matters(self):
        rnd = random.Random(11)
        p = prime_with_smooth(56, 1000, "m", rnd)
        q = prime_without_smooth(56, rnd)
        # p - 1 содержит простые до 1000; при B = 3 найти делитель нельзя
        self.assertIsNone(pollard_p_minus_1(p * q, B=3))
        self.assertEqual(pollard_p_minus_1(p * q, B=1000), p)

    def test_both_smooth_still_splits(self):
        """Если p-1 и q-1 оба гладкие, d = N на последнем шаге: помогает возврат к отдельному простому."""
        rnd = random.Random(12)
        splits = 0
        for _ in range(10):
            p = prime_with_smooth(48, self.B, "m", rnd)
            q = prime_with_smooth(48, self.B, "m", rnd)
            if p == q:
                continue
            d = pollard_p_minus_1(p * q, B=self.B)
            if d is not None:
                assert_divisor(self, p * q, d)
                splits += 1
        self.assertGreaterEqual(splits, 8)

    def test_small_known(self):
        # 2 * 3 * 7 * 11 + 1 = 463 простое; 463 - 1 = 462 = 2*3*7*11
        N = 463 * 100003
        self.assertEqual(pollard_p_minus_1(N, B=11), 463)

    def test_gcd_with_base(self):
        self.assertEqual(pollard_p_minus_1(2 * 100003, B=10, bases=(2,)), 2)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            pollard_p_minus_1(3)


class TestWilliamsPPlus1(unittest.TestCase):
    B = 300

    def test_smooth_p_plus_1(self):
        rnd = random.Random(13)
        for _ in range(8):
            p = prime_with_smooth(56, self.B, "p", rnd)
            q = prime_without_smooth(56, rnd)
            info = {}
            self.assertEqual(williams_p_plus_1(p * q, B=self.B, rng=rnd, info=info), p)
            self.assertGreaterEqual(info["tries"], 1)

    def test_also_works_when_p_minus_1_smooth(self):
        """При ((P^2-4)/p) = 1 метод ведёт себя как (p-1)-метод."""
        rnd = random.Random(14)
        for _ in range(6):
            p = prime_with_smooth(56, self.B, "m", rnd)
            q = prime_without_smooth(56, rnd)
            self.assertEqual(williams_p_plus_1(p * q, B=self.B, rng=rnd), p)

    def test_p_minus_1_fails_where_p_plus_1_succeeds(self):
        rnd = random.Random(15)
        for _ in range(5):
            p = prime_with_smooth(56, self.B, "p", rnd)
            q = prime_without_smooth(56, rnd)
            N = p * q
            self.assertIsNone(pollard_p_minus_1(N, B=self.B))
            self.assertEqual(williams_p_plus_1(N, B=self.B, rng=rnd), p)

    def test_fails_without_smoothness(self):
        rnd = random.Random(16)
        p = prime_without_smooth(48, rnd)
        q = prime_without_smooth(48, rnd)
        self.assertIsNone(williams_p_plus_1(p * q, B=self.B, rng=rnd, tries=5))

    def test_small_known(self):
        # 2*3*5*7*... : p = 2^2*3*5*7 - 1 = 419 простое, p + 1 = 420
        N = 419 * 100003
        d = williams_p_plus_1(N, B=7, rng=random.Random(1))
        self.assertEqual(d, 419)


class TestFermat(unittest.TestCase):
    def test_returns_largest_divisor_up_to_sqrt(self):
        """Метод Ферма даёт разложение N = ab с наименьшей разностью a - b."""
        for N in range(9, 3000, 2):
            if is_prime(N):
                continue
            b = fermat_method(N)
            best = max(d for d in range(1, isqrt(N) + 1) if N % d == 0)
            self.assertEqual(b, best, N)

    def test_primes_return_none(self):
        for p in (5, 7, 10007, 100003):
            self.assertIsNone(fermat_method(p))

    def test_close_factors_are_fast(self):
        rnd = random.Random(17)
        p = random_prime(60, rnd)
        q = p + 2 * 1000                                # |p - q| мало
        while not is_probable_prime(q):
            q += 2
        info = {}
        self.assertEqual(fermat_method(p * q, info=info), p)
        self.assertLess(info["steps"], 10**4)
        self.assertEqual(info["x"] - info["y"], p)
        self.assertEqual(info["x"] + info["y"], q)

    def test_far_factors_hit_limit(self):
        N = 3 * 1000003
        self.assertIsNone(fermat_method(N, max_steps=100))
        self.assertEqual(fermat_method(N), 3)           # без ограничения: x до (N + 1) / 2 - 1 или раньше

    def test_info(self):
        info = {}
        self.assertEqual(fermat_method(5959, info=info), 59)           # 5959 = 59 * 101
        self.assertEqual((info["x"], info["y"]), (80, 21))

    def test_even_rejected(self):
        with self.assertRaises(ValueError):
            fermat_method(100)
        with self.assertRaises(ValueError):
            fermat_method(1)


class TestSieveSmooth(unittest.TestCase):
    @staticmethod
    def brute(F, B, A, C):
        def smooth(n):
            n = abs(n)
            if n == 0:
                return False
            for q in primes_up_to(B):
                while n % q == 0:
                    n //= q
            return n == 1
        return [x for x in range(A, C) if smooth(F(x))]

    def test_against_brute_force(self):
        polys = {"x^2+1": lambda x: x * x + 1,
                 "x^2-2": lambda x: x * x - 2,
                 "x^3-x+5": lambda x: x ** 3 - x + 5,
                 "(x+40)^2-1000": lambda x: (x + 40) ** 2 - 1000,
                 "6x^2+5x-4": lambda x: 6 * x * x + 5 * x - 4}
        for name, F in polys.items():
            for B in (5, 13, 50, 200):
                for A, C in ((-300, 300), (0, 700), (-1000, -400)):
                    self.assertEqual(sieve_smooth(F, B, A, C), self.brute(F, B, A, C), (name, B, A, C))

    def test_prime_powers_are_handled(self):
        F = lambda x: 2**x if False else x * x * x                       # x^3: нужны степени q^l
        self.assertEqual(sieve_smooth(F, 3, 1, 400), self.brute(F, 3, 1, 400))

    def test_empty_interval(self):
        self.assertEqual(sieve_smooth(lambda x: x + 1, 10, 5, 5), [])

    def test_zero_values_skipped(self):
        res = sieve_smooth(lambda x: x, 10, -5, 6)
        self.assertNotIn(0, res)
        self.assertEqual(res, [x for x in range(-5, 6) if x != 0])


class TestDixon(unittest.TestCase):
    def test_semiprimes(self):
        rnd = random.Random(18)
        for bits in (20, 28, 36):
            for _ in range(3):
                N, _, _ = semiprime(bits, rnd)
                info = {}
                assert_divisor(self, N, dixon(N, rng=rnd, info=info))

    def test_three_prime_factors(self):
        N = 1009 * 1013 * 1019
        for seed in range(3):
            assert_divisor(self, N, dixon(N, B=30, rng=random.Random(seed)))

    def test_step2_gcd_with_x(self):
        """Шаг 2: если 1 < (x, N) < N, делитель найден сразу."""
        class SeqRng:
            def __init__(self, first):
                self.first, self.rnd = list(first), random.Random(0)

            def randrange(self, lo, hi=None):
                return self.first.pop(0) if self.first else self.rnd.randrange(lo, hi)
        N = 1009 * 1013 * 1019
        info = {}
        self.assertEqual(dixon(N, B=30, rng=SeqRng([1013 * 7]), info=info), 1013)
        self.assertEqual(info["trials"], 0)

    def test_step1_small_factor(self):
        self.assertEqual(dixon(3 * 1000003 * 1000033, B=50), 3)

    def test_relations_count(self):
        info = {}
        N = 1000003 * 1000033
        dixon(N, rng=random.Random(1), info=info)
        self.assertGreaterEqual(info["relations"], info["factor_base"] + 5)

    def test_reproducible(self):
        N = 1000003 * 1000033
        self.assertEqual(dixon(N, rng=random.Random(2)), dixon(N, rng=random.Random(2)))

    def test_invalid_input(self):
        for N in (1, 4, 100, 9, 3**5 * 1, 10007, 1009**2):
            with self.assertRaises(ValueError):
                dixon(N)


class TestQuadraticSieve(unittest.TestCase):
    def test_semiprimes(self):
        rnd = random.Random(19)
        for bits in (24, 32, 40, 48, 56, 64, 72):
            for _ in range(3):
                N, _, _ = semiprime(bits, rnd)
                assert_divisor(self, N, quadratic_sieve(N))

    def test_many_factors_and_close_primes(self):
        for N in (1009 * 1013 * 1019 * 1021, 1000003 * 1000033, 999983 * 1000003):
            assert_divisor(self, N, quadratic_sieve(N))

    def test_small_composites(self):
        for N in range(9, 400, 2):
            if is_prime(N) or perfect_power(N):
                continue
            assert_divisor(self, N, quadratic_sieve(N))

    def test_explicit_parameters(self):
        N = 1000003 * 1000033
        info = {}
        d = quadratic_sieve(N, B=200, block=1000, info=info)
        assert_divisor(self, N, d)
        self.assertEqual(info["B"], 200)
        self.assertGreaterEqual(info["relations"], info["factor_base"])

    def test_returns_none_when_sieve_too_small(self):
        N, _, _ = semiprime(64, random.Random(20))
        self.assertIsNone(quadratic_sieve(N, B=50, block=100, max_blocks=2))

    def test_relations_reproduce_f_with_sign(self):
        """Соотношение: (x+H)^2 = F(x) = ± prod q^l (mod N), знак - в индексе 0."""
        N = 1009 * 1013                       # небольшое N: много гладких значений обоих знаков
        H = isqrt(N) + 1
        F = lambda x: (x + H) ** 2 - N
        fb = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]
        found_neg = found_pos = 0
        for x in range(-1000, 3000):
            rel = _relation(x, F, H, N, fb)
            v = F(x)
            if rel is None:
                continue
            X, exps = rel
            self.assertEqual(X, (x + H) % N)
            prod, sign = 1, 1
            for idx, e in exps:
                if idx == 0:
                    sign = -1
                    self.assertEqual(e, 1)
                else:
                    prod *= fb[idx - 1] ** e
            self.assertEqual(sign * prod, v)
            self.assertEqual(sign == -1, v < 0)
            found_neg += v < 0
            found_pos += v > 0
        self.assertGreater(found_neg, 0)
        self.assertGreater(found_pos, 0)

    def test_relation_not_smooth(self):
        N = 1000003 * 1000033
        H = isqrt(N) + 1
        F = lambda x: (x + H) ** 2 - N
        self.assertIsNone(_relation(0, F, H, N, [2, 3]))

    def test_polynomial_identity(self):
        """F(x) = (x + H)^2 - N, поэтому F(x) = (x + H)^2 (mod N)."""
        N = 1000003 * 1000033
        H = isqrt(N) + 1
        J = H * H - N
        for x in (-5, 0, 3, 100):
            self.assertEqual(J + 2 * H * x + x * x, (x + H) ** 2 - N)

    def test_invalid_input(self):
        for N in (1, 4, 100, 10007, 1009**2, 3**7):
            with self.assertRaises(ValueError):
                quadratic_sieve(N)


class TestFactorize(unittest.TestCase):
    def test_small_numbers(self):
        for N in range(1, 400):
            f = factorize(N)
            prod = 1
            for p in f:
                self.assertTrue(is_prime(p))
                prod *= p
            self.assertEqual(prod, N)
            self.assertEqual(f, sorted(f))

    def test_one_and_prime(self):
        self.assertEqual(factorize(1), [])
        self.assertEqual(factorize(2**61 - 1), [2**61 - 1])

    def test_prime_powers_and_large_parts(self):
        N = 2**10 * 3**5 * 1000003**3 * 999983 * 1000033
        self.assertEqual(factorize(N), [2] * 10 + [3] * 5 + [999983] + [1000003] * 3 + [1000033])

    def test_semiprime_auto(self):
        rnd = random.Random(21)
        N, p, q = semiprime(64, rnd)
        self.assertEqual(factorize(N), sorted([p, q]))

    def test_every_method(self):
        N = 1009 * 1013 * 1019
        for method in ("trial_division", "pollard_rho", "fermat", "dixon", "quadratic_sieve"):
            self.assertEqual(factorize(N, method), [1009, 1013, 1019], method)

    def test_perfect_powers_with_relation_methods(self):
        """Диксон и решето не применимы к степеням: factorize выделяет их заранее."""
        for method in ("dixon", "quadratic_sieve"):
            self.assertEqual(factorize((1009 * 1013) ** 2, method), [1009] * 2 + [1013] * 2)
            self.assertEqual(factorize(1000003 ** 3 * 1009 * 1013, method),
                             [1009, 1013] + [1000003] * 3)

    def test_find_factor_dispatch(self):
        N = 1000003 * 1000033
        for method, kw in (("trial_division", {"r": 4}), ("pollard_rho", {}), ("fermat", {}),
                           ("dixon", {}), ("quadratic_sieve", {})):
            assert_divisor(self, N, find_factor(N, method, **kw))
        with self.assertRaises(ValueError):
            find_factor(N, "magic")

    def test_invalid(self):
        with self.assertRaises(ValueError):
            factorize(0)


if __name__ == "__main__":
    unittest.main()
