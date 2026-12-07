"""
Методы факторизации целых чисел
(по материалам «Разложение целых чисел на множители» и «Разложение чисел на простые множители»).

Реализованы:
    trial_division        - метод пробных делений (все числа и арифметические прогрессии);
    pollard_rho           - ρ-метод Полларда;
    pollard_p_minus_1     - (p-1)-метод Полларда;
    williams_p_plus_1     - (p+1)-метод Вильямса;
    fermat_method         - метод Ферма;
    dixon                 - алгоритм Диксона;
    quadratic_sieve       - метод квадратичного решета.

Все методы принимают составное N и возвращают нетривиальный делитель d,
1 < d < N, либо None, если делитель найти не удалось. Параметр `info` (словарь)
заполняется статистикой работы (число делений, итераций, найденных соотношений и т. д.),
`rng` - генератор случайных чисел с методом randrange (для воспроизводимости).
Функция factorize(N) раскладывает число на простые множители полностью.
"""
import random
from math import ceil, exp, gcd, isqrt, log

# ----------------------------------------------------------------------
# Вспомогательные функции
# ----------------------------------------------------------------------


def primes_up_to(n: int) -> list:
    """Простые числа <= n (решето Эратосфена)."""
    if n < 2:
        return []
    sieve = bytearray([1]) * (n + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, isqrt(n) + 1):
        if sieve[i]:
            sieve[i * i::i] = bytearray(len(range(i * i, n + 1, i)))
    return [i for i, f in enumerate(sieve) if f]


_MR_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)


def is_probable_prime(n: int) -> bool:
    """Тест Миллера - Рабина; детерминирован для n < 3.3 * 10^24."""
    if n < 2:
        return False
    for q in _MR_BASES:
        if n % q == 0:
            return n == q
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in _MR_BASES:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def perfect_power(n: int):
    """Если n = b^k, k >= 2, возвращает (b, k) с наибольшим k, иначе None."""
    for k in range(n.bit_length(), 1, -1):
        lo, hi = 1, 1 << (n.bit_length() // k + 1)
        while lo < hi:                       # целый корень k-й степени
            mid = (lo + hi + 1) // 2
            if mid ** k <= n:
                lo = mid
            else:
                hi = mid - 1
        if lo > 1 and lo ** k == n:
            return lo, k
    return None


def _sqrt_mod_prime(a: int, p: int) -> int:
    """Квадратный корень из вычета a по нечётному простому p (алгоритм Чипполы)."""
    a %= p
    if p == 2 or a == 0:
        return a
    rnd = random.Random(p)
    while True:
        b = rnd.randrange(p)
        if pow((b * b - 4 * a) % p, (p - 1) // 2, p) == p - 1:   # ((b^2-4a)/p) = -1
            break

    def mul(x, y):                                               # в Z_p[y]/(y^2 - b*y + a)
        t = x[1] * y[1] % p
        return ((x[0] * y[0] - a * t) % p, (x[0] * y[1] + x[1] * y[0] + b * t) % p)
    res, base, e = (1, 0), (0, 1), (p + 1) // 2
    while e:
        if e & 1:
            res = mul(res, base)
        base = mul(base, base)
        e >>= 1
    return res[0]


def _check_composite_input(N: int, odd: bool = False) -> None:
    if N < 4:
        raise ValueError("N должно быть составным числом")
    if odd and N % 2 == 0:
        raise ValueError("метод применим к нечётным N")


def _check_relations_method(N: int) -> None:
    """Диксон и решето: N нечётное составное и не степень простого."""
    _check_composite_input(N, odd=True)
    if is_probable_prime(N):
        raise ValueError("N простое: разлагать нечего")
    if perfect_power(N) is not None:
        raise ValueError("N - степень числа: метод применим к N, не являющимся степенью")


# ----------------------------------------------------------------------
# 1. Метод пробных делений
# ----------------------------------------------------------------------


def trial_division(N: int, r: int = 0, info: dict = None):
    """
    Наименьший простой делитель N, не превосходящий sqrt(N), или None (N простое).

    r = 0 - первый способ: делим на все числа 2, 3, ..., [sqrt(N)] (O(sqrt(N) log^2 N)).
    r > 0 - второй способ: сначала делим на r первых простых, затем на числа из
            арифметических прогрессий a + d*n, где d = p_1 * ... * p_r, (a, d) = 1;
            всего порядка sqrt(N) * phi(d) / d делений.
    В info['divisions'] записывается число выполненных делений.
    """
    if N < 2:
        raise ValueError("N должно быть >= 2")
    limit = isqrt(N)
    divisions = 0
    result = None
    small = primes_up_to(200)[:r] if r > 0 else []
    for p in small:
        if p > limit:
            break
        divisions += 1
        if N % p == 0:
            result = p
            break
    else:
        d = 1
        for p in small:
            d *= p
        residues = [a for a in range(1, d + 1) if gcd(a, d) == 1] if d > 1 else [1]
        n = 0
        done = False
        while not done:
            for a in residues:
                x = a + d * n
                if x == 1:
                    continue
                if x > limit:
                    done = True
                    break
                divisions += 1
                if N % x == 0:
                    result, done = x, True
                    break
            n += 1
    if info is not None:
        info["divisions"] = divisions
    return result


# ----------------------------------------------------------------------
# 2. ρ-метод Полларда
# ----------------------------------------------------------------------


def pollard_rho(N: int, eps: float = 0.01, rng=None, max_restarts: int = 20, info: dict = None):
    """
    ρ-метод Полларда с f(x) = x^2 + c, случайными c и x0.

    Шаг 1: T1 = 4 * [sqrt(2 * sqrt(N) * ln(1/eps))] + 1 - число членов последовательности.
    Шаги 3-4: x_{i+1} = f(x_i) mod N; при 2^h <= i < 2^(h+1) вычисляется
              d = (x_i - x_k, N), k = 2^h - 1.
    Если 1 < d < N - делитель найден; d = 1 - идём дальше; d = N - выбираем новые c и x0.
    Если за T1 членов делитель не найден, попытка заканчивается; всего попыток max_restarts.
    Делитель находится с вероятностью не менее 1 - eps (при наличии делителя p <= sqrt(N)).
    """
    _check_composite_input(N)
    if N % 2 == 0:
        return 2
    rng = rng if rng is not None else random
    T1 = 4 * isqrt(2 * isqrt(N) * max(1, int(1000 * log(1 / eps))) // 1000) + 1
    iterations = restarts = 0
    result = None
    for restarts in range(1, max_restarts + 1):
        c = rng.randrange(1, N - 1)
        x = rng.randrange(N)
        mark, h = x, 0                               # mark = x_k, k = 2^h - 1
        hit_N = False
        for i in range(1, T1 + 1):
            x = (x * x + c) % N
            iterations += 1
            d = gcd(x - mark, N)
            if d == N:
                hit_N = True
                break
            if d > 1:
                result = d
                break
            if i == (1 << (h + 1)) - 1:              # конец блока 2^h <= i < 2^(h+1)
                mark, h = x, h + 1
        if result is not None:
            break
    if info is not None:
        info.update(iterations=iterations, restarts=restarts, T1=T1)
    return result


# ----------------------------------------------------------------------
# 3. (p-1)-метод Полларда и (p+1)-метод Вильямса
# ----------------------------------------------------------------------


def _prime_powers(B: int) -> list:
    """Пары (q, q^e), q^e - наибольшая степень простого q, не превосходящая B."""
    out = []
    for q in primes_up_to(B):
        qe = q
        while qe * q <= B:
            qe *= q
        out.append((q, qe))
    return out


def pollard_p_minus_1(N: int, B: int = 10**5, bases=(2, 3, 5, 7), info: dict = None):
    """
    (p-1)-метод Полларда. Если p | N и p-1 является B-гладким, то для M, делящегося на
    p-1 (M = произведение q^e, q^e <= B), a^M = 1 (mod p), и d = (a^M - 1, N) делит N.
    Трудоёмкость O(pi(B) log^3 N). Если d = N, то при данном основании возвращаемся к
    последнему простому и применяем его по одному разу; затем пробуем следующее основание.
    """
    _check_composite_input(N)
    powers = _prime_powers(B)
    steps = 0
    for a in bases:
        a %= N
        d = gcd(a, N)
        if 1 < d < N:
            return d
        x = a
        for q, qe in powers:
            prev = x
            x = pow(x, qe, N)
            steps += 1
            d = gcd(x - 1, N)
            if d == 1:
                continue
            if d < N:
                if info is not None:
                    info.update(base=a, prime_steps=steps, q=q)
                return d
            y, ok = prev, False                      # d == N: уточняем, применяя q по одному
            while qe > 1:
                y = pow(y, q, N)
                qe //= q
                g = gcd(y - 1, N)
                if 1 < g < N:
                    if info is not None:
                        info.update(base=a, prime_steps=steps, q=q)
                    return g
                if g == N:
                    break
            break
    if info is not None:
        info.update(base=None, prime_steps=steps)
    return None


def lucas_v(k: int, P: int, N: int) -> int:
    """V_k(P) mod N: V_0 = 2, V_1 = P, V_{n+1} = P*V_n - V_{n-1} (лестница Люка)."""
    a, b = 2, P % N                                  # (V_n, V_{n+1}) при n = 0
    for bit in bin(k)[2:]:
        if bit == "1":
            a, b = (a * b - P) % N, (b * b - 2) % N
        else:
            a, b = (a * a - 2) % N, (a * b - P) % N
    return a


def williams_p_plus_1(N: int, B: int = 10**5, tries: int = 12, rng=None, info: dict = None):
    """
    (p+1)-метод Вильямса. Берём последовательность Люка V_n(P). Если p | N,
    ((P^2-4)/p) = -1 и p+1 - B-гладкое, то V_M = 2 (mod p) для M, кратного p+1, и
    d = (V_M - 2, N) делит N. (При ((P^2-4)/p) = 1 метод работает как (p-1)-метод.)
    Используется V_m(V_n(P)) = V_mn(P). Для случайных P условие на символ выполняется
    с вероятностью 1/2, поэтому пробуем несколько значений P.
    Трудоёмкость O(pi(B) log^3 N).
    """
    _check_composite_input(N)
    rng = rng if rng is not None else random
    powers = _prime_powers(B)
    steps = 0
    for t in range(1, tries + 1):
        P = rng.randrange(3, N - 1)
        d = gcd(P * P - 4, N)
        if 1 < d < N:
            return d
        v = P
        for q, qe in powers:
            prev = v
            v = lucas_v(qe, v, N)
            steps += 1
            d = gcd(v - 2, N)
            if d == 1:
                continue
            if d < N:
                if info is not None:
                    info.update(P=P, tries=t, prime_steps=steps, q=q)
                return d
            y = prev                                 # d == N: применяем q по одному разу
            while qe > 1:
                y = lucas_v(q, y, N)
                qe //= q
                g = gcd(y - 2, N)
                if 1 < g < N:
                    if info is not None:
                        info.update(P=P, tries=t, prime_steps=steps, q=q)
                    return g
                if g == N:
                    break
            break
    if info is not None:
        info.update(P=None, tries=tries, prime_steps=steps)
    return None


# ----------------------------------------------------------------------
# 4. Метод Ферма
# ----------------------------------------------------------------------


def fermat_method(N: int, max_steps: int = None, info: dict = None):
    """
    Метод Ферма: N = x^2 - y^2 = (x + y)(x - y), [sqrt(N)] <= x <= (N+1)/2.
    Для каждого x вычисляем t = x^2 - N и проверяем, что t = y^2 (y = [sqrt(t)]).
    Возвращает меньший делитель b = x - y (N = a*b, a = x + y), None если N простое
    или за max_steps значений x делитель не найден. Эффективен, если делители
    близки к sqrt(N); в худшем случае O(N log^2 N). Информация: info['x'], info['y'], info['steps'].
    """
    _check_composite_input(N, odd=True)
    x = isqrt(N)
    if x * x < N:
        x += 1
    steps = 0
    result = None
    while x <= (N + 1) // 2:
        t = x * x - N
        y = isqrt(t)
        if y * y == t:
            b = x - y
            if b > 1:
                result = b
                if info is not None:
                    info.update(x=x, y=y)
            break                                    # b = 1: N простое
        x += 1
        steps += 1
        if max_steps is not None and steps >= max_steps:
            break
    if info is not None:
        info["steps"] = steps
    return result


# ----------------------------------------------------------------------
# Линейная алгебра над GF(2) и построение разложения по соотношениям
# (общая часть алгоритма Диксона и квадратичного решета)
# ----------------------------------------------------------------------


def _factor_over_base(b: int, base: list):
    """Показатели разложения b над факторной базой: список (индекс, степень) или None."""
    exps = []
    for i, q in enumerate(base):
        if b % q == 0:
            e = 0
            while b % q == 0:
                b //= q
                e += 1
            exps.append((i, e))
            if b == 1:
                break
    return exps if b == 1 else None


def _gf2_dependencies(masks: list) -> list:
    """Линейные зависимости строк-масок над GF(2): список масок номеров строк."""
    pivots = {}
    deps = []
    for j, v in enumerate(masks):
        comb = 1 << j
        while v:
            h = v.bit_length() - 1
            if h in pivots:
                pv, pc = pivots[h]
                v ^= pv
                comb ^= pc
            else:
                pivots[h] = (v, comb)
                break
        else:
            deps.append(comb)
    return deps


def _combine(rows: list, values: list, N: int, max_combos: int = 4096):
    """
    Шаги 4-5 алгоритма Диксона: по строкам (x_j, exps_j), где x_j^2 = ± prod q_i^l_ji (mod N),
    находит комбинацию с чётными суммарными показателями, x = prod x_j, y = prod q_i^(sum/2),
    и d = (x - y, N). values[i] - простое для индекса i (None для знака -1).
    """
    masks = []
    for _, exps in rows:
        m = 0
        for i, e in exps:
            if e & 1:
                m |= 1 << i
        masks.append(m)
    deps = _gf2_dependencies(masks)
    k = min(len(deps), 12)
    comb = 0
    for g in range(1, min(1 << k, max_combos + 1)):  # коды Грея: перебор всех комбинаций
        comb ^= deps[(g & -g).bit_length() - 1]
        if comb == 0:
            continue
        x, total = 1, {}
        for j, (xj, exps) in enumerate(rows):
            if comb >> j & 1:
                x = x * xj % N
                for i, e in exps:
                    total[i] = total.get(i, 0) + e
        y = 1
        for i, e in total.items():
            if values[i] is not None:
                y = y * pow(values[i], e // 2, N) % N
        d = gcd(x - y, N)
        if 1 < d < N:
            return d
    return None


def _default_bound(N: int, c: float) -> int:
    """B = exp(c * sqrt(ln N * ln ln N)): оптимальное значение порядка L_N(1/2, c)."""
    lnN = N.bit_length() * log(2)
    return max(30, int(exp(c * (lnN * log(lnN)) ** 0.5)))


# ----------------------------------------------------------------------
# 5. Алгоритм Диксона
# ----------------------------------------------------------------------


def dixon(N: int, B: int = None, delta: int = 5, rng=None, max_rounds: int = 30, info: dict = None):
    """
    Алгоритм Диксона. N - нечётное составное, не степень.

    Шаг 1: факторная база S_B = {2, 3, 5, ..., q <= B}; если q | N для некоторого q - готово.
    Шаги 2-3: случайные x, 0 < x < N; d = (x, N); b = x^2 mod N; если b - B-гладкое, запоминаем
              строку показателей. Повторяем, пока строк не станет pi(B) + delta.
    Шаг 4: нетривиальная комбинация строк, дающая нулевую строку по mod 2.
    Шаг 5: x = prod x_j^z_j, y = prod q_i^(sum z_j l_ji / 2), d = (x - y, N); при d in {1, N}
           пробуем другую комбинацию (их не менее 2^delta - 1), затем добавляем новые строки.
    """
    _check_relations_method(N)
    rng = rng if rng is not None else random
    B = B if B is not None else _default_bound(N, 0.7071)
    base = primes_up_to(B)
    for q in base:                                              # шаг 1
        if N % q == 0:
            return q
    rows, trials = [], 0
    need = len(base) + delta
    result = None
    for _ in range(max_rounds):
        while len(rows) < need:                                 # шаги 2-3
            x = rng.randrange(2, N - 1)
            d = gcd(x, N)
            if 1 < d < N:
                result = d
                break
            trials += 1
            exps = _factor_over_base(x * x % N, base)
            if exps is not None:
                rows.append((x, exps))
        if result is None:
            result = _combine(rows, base, N)                    # шаги 4-5
        if result is not None:
            break
        need = len(rows) + delta                                # новые строки
    if info is not None:
        info.update(B=B, factor_base=len(base), relations=len(rows), trials=trials)
    return result


# ----------------------------------------------------------------------
# 6. Метод решета и квадратичное решето
# ----------------------------------------------------------------------


def _relation(x: int, F, H: int, N: int, fb: list):
    """Соотношение (x + H)^2 = F(x) (mod N) с разложением F(x) = ± prod q^l над базой fb.
    Индекс 0 - знак (-1), индекс k + 1 - fb[k]. None, если F(x) не раскладывается над fb."""
    v = F(x)
    exps = _factor_over_base(abs(v), fb)
    if exps is None:
        return None
    exps = [(k + 1, e) for k, e in exps]
    if v < 0:
        exps.append((0, 1))
    return ((x + H) % N, exps)


class _Roots:
    """Корни F(x) = 0 (mod q^l) для простых q; корни по модулю q^l поднимаются до q^(l+1)."""

    def __init__(self, F, primes, roots1=None):
        self.F = F
        self.data = {}
        for q in primes:
            r1 = roots1(q) if roots1 is not None else [x for x in range(q) if F(x) % q == 0]
            if r1:
                self.data[q] = [(q, r1)]

    def levels(self, q, upto):
        """Список (q^l, корни) для всех l, при которых q^l <= upto (и корни существуют)."""
        lv = self.data[q]
        while lv[-1][0] * q <= upto:
            qp, rs = lv[-1]
            nxt = [r + t * qp for r in rs for t in range(q)
                   if self.F(r + t * qp) % (qp * q) == 0]
            if not nxt:
                break
            lv.append((qp * q, nxt))
        return lv


def _sieve_block(F, roots: _Roots, lo: int, hi: int) -> list:
    """Шаги 1-2 метода решета на [lo, hi): ячейка T(x) = F(x) делится на q для каждого
    q^l и x = x0 + h*q^l, F(x0) = 0 (mod q^l); F(x) гладкое, если T(x) = +-1."""
    T = [F(x) for x in range(lo, hi)]
    M = max(abs(t) for t in T)
    for q in roots.data:
        for qp, rs in roots.levels(q, M):
            for r in rs:
                for i in range((r - lo) % qp, hi - lo, qp):
                    T[i] //= q
    return [lo + i for i, t in enumerate(T) if t == 1 or t == -1]


def sieve_smooth(F, B: int, A: int, C: int, roots1=None) -> list:
    """
    Метод решета построения B-гладких чисел: все x из [A, C) такие, что F(x) != 0 является
    B-гладким. F - функция (значение многочлена из Z[X] в целой точке).
    Вместо перебора и пробных делений (O((C-A) pi(B) log^2 M)) значения просеиваются по
    простым q <= B и их степеням. roots1(q) - необязательная функция, возвращающая корни
    F(x) = 0 (mod q) (по умолчанию корни ищутся перебором x = 0..q-1).
    """
    if C <= A:
        return []
    roots = _Roots(F, primes_up_to(B), roots1)
    return _sieve_block(F, roots, A, C)


def quadratic_sieve(N: int, B: int = None, delta: int = 5, block: int = None,
                    max_blocks: int = 150, info: dict = None):
    """
    Метод квадратичного решета (К. Померанц). N - нечётное составное, не степень.

    H = [sqrt(N)] + 1, J = H^2 - N, F(X) = J + 2HX + X^2 = (X + H)^2 - N, так что
    F(X) = (X + H)^2 (mod N). Факторная база: -1 (знак), 2 и простые q <= B, для которых
    N - квадратичный вычет (иначе q не делит ни одно F(x)); корни F(x) = 0 (mod q) -
    это -H +- sqrt(N) (корень по модулю q - алгоритм Чипполы).
    B-гладкие значения F(x) на отрезках [jL, (j+1)L) и [-(j+1)L, -jL) находятся методом решета
    (sieve_smooth), разложение каждого - делением на элементы факторной базы.
    Когда соотношений больше размера базы, применяются шаги 4-5 алгоритма Диксона.
    Если B не задано, при неудаче факторная база увеличивается.
    """
    _check_relations_method(N)
    if B is None:
        B0 = max(100, _default_bound(N, 0.55))
        for k in range(4):
            d = quadratic_sieve(N, int(B0 * 1.6 ** k), delta, block, max_blocks, info)
            if d is not None:
                return d
        return None
    primes = primes_up_to(B)
    for q in primes:
        if N % q == 0:
            return q
    H = isqrt(N) + 1
    F = lambda x: (x + H) ** 2 - N

    fb = [2] + [q for q in primes if q > 2 and pow(N % q, (q - 1) // 2, q) == 1]
    values = [None] + fb                                        # индекс 0 - знак (-1)
    L = block if block is not None else max(2000, 8 * B)

    def roots1(q):
        if q == 2:
            return [x for x in (0, 1) if F(x) % 2 == 0]
        z = _sqrt_mod_prime(N % q, q)
        return sorted({(z - H) % q, (-z - H) % q})

    roots = _Roots(F, fb, roots1)
    rows, seen = [], set()
    need = len(fb) + 1 + delta
    result, sieved = None, 0
    for j in range(max_blocks):
        for lo, hi in ((j * L, (j + 1) * L), (-(j + 1) * L, -j * L)):
            for x in _sieve_block(F, roots, lo, hi):
                rel = _relation(x, F, H, N, fb)
                if rel is None or x in seen:                    # (None не должно случаться)
                    continue
                seen.add(x)
                rows.append(rel)
            sieved += hi - lo
        if len(rows) >= need:
            result = _combine(rows, values, N)
            if result is not None:
                break
            need = len(rows) + delta
    if info is not None:
        info.update(B=B, factor_base=len(fb) + 1, relations=len(rows), sieved=sieved, blocks=j + 1)
    return result


# ----------------------------------------------------------------------
# Полное разложение
# ----------------------------------------------------------------------

METHODS = {
    "trial_division": lambda N, **kw: trial_division(N, **kw),
    "pollard_rho": lambda N, **kw: pollard_rho(N, **kw),
    "pollard_p_minus_1": lambda N, **kw: pollard_p_minus_1(N, **kw),
    "williams_p_plus_1": lambda N, **kw: williams_p_plus_1(N, **kw),
    "fermat": lambda N, **kw: fermat_method(N, **kw),
    "dixon": lambda N, **kw: dixon(N, **kw),
    "quadratic_sieve": lambda N, **kw: quadratic_sieve(N, **kw),
}


def find_factor(N: int, method: str = "pollard_rho", **kwargs):
    """Нетривиальный делитель составного N выбранным методом (или None)."""
    if method not in METHODS:
        raise ValueError(f"неизвестный метод: {method}")
    return METHODS[method](N, **kwargs)


def factorize(N: int, method: str = "auto", rng=None) -> list:
    """
    Разложение N >= 1 на простые множители (по возрастанию, с повторениями).

    method = 'auto': малые простые делители отбрасываются пробными делениями,
    остальное разбивается ρ-методом Полларда, а при неудаче - квадратичным решетом.
    Другое значение - имя метода из METHODS (для составных частей, не являющихся
    степенями, и нечётных, если метод этого требует).
    """
    if N < 1:
        raise ValueError("N должно быть натуральным")
    rng = rng if rng is not None else random.Random(0)
    factors = []
    for p in primes_up_to(1000):
        while N % p == 0:
            factors.append(p)
            N //= p
    stack = [N] if N > 1 else []
    while stack:
        n = stack.pop()
        if is_probable_prime(n):
            factors.append(n)
            continue
        pw = perfect_power(n)
        if pw is not None:
            stack.extend([pw[0]] * pw[1])
            continue
        if method == "auto":
            d = pollard_rho(n, eps=0.001, rng=rng, max_restarts=5)
            if d is None:
                d = quadratic_sieve(n)
        else:
            kw = {"rng": rng} if method in ("pollard_rho", "williams_p_plus_1", "dixon") else {}
            d = find_factor(n, method, **kw)
        if d is None:
            raise RuntimeError(f"метод {method} не нашёл делитель числа {n}")
        stack.extend([d, n // d])
    return sorted(factors)


if __name__ == "__main__":
    N = 1000036000099                       # 1000003 * 1000033
    for name, call in (("пробные деления", lambda: trial_division(N, r=4)),
                       ("ρ-метод Полларда", lambda: pollard_rho(N, rng=random.Random(1))),
                       ("метод Ферма", lambda: fermat_method(N)),
                       ("Диксон", lambda: dixon(N, rng=random.Random(1))),
                       ("квадратичное решето", lambda: quadratic_sieve(N))):
        d = call()
        print(f"{name:20s}: {d} * {N // d}")
        assert N % d == 0 and 1 < d < N
    print("разложение:", factorize(N))
