import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import time
from scipy import stats
import warnings
import galois
import reedsolo
warnings.filterwarnings('ignore')

# Модели каналов

class BSCChannel:
    def __init__(self, p):
        self.p = p
    
    def transmit(self, bits):
        bits = np.asarray(bits)
        errors = np.random.random(len(bits)) < self.p
        return bits ^ errors, errors


class SymbolErrorChannel:
    def __init__(self, p_sym, field_size):
        self.p_sym = p_sym
        self.field_size = field_size
    
    def transmit(self, symbols):
        symbols = np.asarray(symbols)
        received = symbols.copy()
        errors = np.zeros(len(symbols), dtype=bool)
        
        for i in range(len(symbols)):
            if np.random.random() < self.p_sym:
                new_sym = np.random.randint(0, self.field_size)
                while new_sym == symbols[i]:
                    new_sym = np.random.randint(0, self.field_size)
                received[i] = new_sym
                errors[i] = True
        
        return received, errors

class BurstChannel:
    def __init__(self, burst_length, p_burst, p_bit_error=0.5):
        self.burst_length = burst_length
        self.p_burst = p_burst
        self.p_bit_error = p_bit_error
    
    def transmit(self, bits):
        bits = np.asarray(bits)
        received = bits.copy()
        errors = np.zeros(len(bits), dtype=bool)
        
        i = 0
        while i < len(bits):
            if np.random.random() < self.p_burst:
                burst_len = min(self.burst_length, len(bits) - i)
                for j in range(burst_len):
                    if np.random.random() < self.p_bit_error:
                        received[i + j] ^= 1
                        errors[i + j] = True
                i += burst_len
            else:
                i += 1
        
        return received, errors

# Валидация

def validate_codecs():
    print("\n" + "="*60)
    print("ВАЛИДАЦИЯ НА ИЗВЕСТНЫХ ВЕКТОРАХ")
    print("="*60)
    
    # Валидация RS(255,223)
    GF256 = galois.GF(2**8)
    rs_codec = galois.ReedSolomon(255, 223, field=GF256)
    
    test_vectors_rs = [
        GF256(list(range(223))),
        GF256([0]*223),
        GF256([255]*223),
        GF256([1,2,3,4,5] + [0]*218),
        GF256([255-i for i in range(223)])
    ]
    
    for i, msg in enumerate(test_vectors_rs):
        codeword = rs_codec.encode(msg)
        decoded = rs_codec.decode(codeword)
        assert np.array_equal(msg, decoded[:223]), f"RS тест {i+1} провален"
        print(f"RS тест {i+1} пройден")
    
    # Валидация BCH(15,7)
    bch_codec = galois.BCH(15, 7, field=galois.GF(2))
    
    test_vectors_bch = [
        np.array([1,0,1,0,1,0,1]),
        np.array([1,1,1,1,1,1,1]),
        np.array([0,0,0,0,0,0,0]),
        np.array([1,0,0,1,0,0,1]),
        np.array([0,1,0,1,0,1,0])
    ]
    
    for i, msg in enumerate(test_vectors_bch):
        codeword = bch_codec.encode(msg)
        decoded = bch_codec.decode(codeword)
        assert np.array_equal(msg, decoded[:7]), f"BCH тест {i+1} провален"
        print(f"BCH тест {i+1} пройден")
    
    print("Валидация успешна!")

# Доп функции

def calc_ci(fer, n, confidence=0.95):
    if fer == 0:
        return (0, 1 - (1 - confidence)**(1/n))
    if fer == 1:
        return ((1 - confidence)**(1/n), 1)
    z = 1.96
    se = np.sqrt(fer * (1 - fer) / n)
    return (max(0, fer - z * se), min(1, fer + z * se))


def rs_to_bits(symbols):
    bits = np.zeros(60, dtype=np.uint8)
    for i, sym in enumerate(symbols):
        val = int(sym)
        for j in range(4):
            bits[i*4 + j] = (val >> (3 - j)) & 1
    return bits


def bits_to_rs(bits):
    GF16 = galois.GF(2**4)
    if len(bits) < 60:
        bits = np.pad(bits[:60], (0, 60 - len(bits)))
    symbols = np.zeros(15, dtype=np.uint8)
    for i in range(15):
        val = 0
        for j in range(4):
            val = (val << 1) | bits[i*4 + j]
        symbols[i] = val
    return GF16(symbols)


def print_table_ci(p_values, fers, ci_lows, ci_ups, title="Доверительные интервалы"):
    print(f"\n{title}:")
    print(f"{'p':<12} {'FER':<12} {'95% CI нижн.':<15} {'95% CI верхн.':<15}")
    print("-" * 55)
    for i, p in enumerate(p_values):
        print(f"{p:.4f}     {fers[i]:.6f}     {ci_lows[i]:.6f}        {ci_ups[i]:.6f}")

# Направление А

class DirectionA:
    def __init__(self, n=255, k=223):
        self.n = n
        self.k = k
        self.GF = galois.GF(2**8)
        self.rs_galois = galois.ReedSolomon(n, k, field=self.GF)
        self.rs_reedsolo = reedsolo.RSCodec(n - k)
    
    def run(self, p_values, n_blocks=100000):
        results = {
            'galois': {'fer': [], 'ber': [], 'time': [], 'ci_low': [], 'ci_up': [], 'throughput': []},
            'reedsolo': {'fer': [], 'ber': [], 'time': [], 'ci_low': [], 'ci_up': [], 'throughput': []}
        }
        
        print("\n" + "="*70)
        print("Напрвление А")
        print("="*70)
        
        for p in tqdm(p_values, desc="Направление А"):
            channel = BSCChannel(p)
            
            # Galois
            n_err, n_bit_err, total_time = 0, 0, 0
            for _ in range(n_blocks):
                data = np.random.randint(0, 256, self.k)
                start = time.perf_counter()
                encoded = self.rs_galois.encode(self.GF(data))
                bits = np.unpackbits(np.array(encoded, dtype=np.uint8))
                received_bits, _ = channel.transmit(bits)
                received_sym = self.GF(np.packbits(received_bits)[:self.n])
                try:
                    decoded = self.rs_galois.decode(received_sym)
                    if not np.array_equal(decoded, self.GF(data)):
                        n_err += 1
                        n_bit_err += np.sum(decoded != self.GF(data)) * 8
                except:
                    n_err += 1
                    n_bit_err += self.k * 8
                total_time += time.perf_counter() - start
            
            fer = n_err / n_blocks
            ber = n_bit_err / (n_blocks * self.k * 8)
            ci_low, ci_up = calc_ci(fer, n_blocks)
            
            results['galois']['fer'].append(fer)
            results['galois']['ber'].append(ber)
            results['galois']['time'].append(total_time / n_blocks)
            results['galois']['ci_low'].append(ci_low)
            results['galois']['ci_up'].append(ci_up)
            results['galois']['throughput'].append(self.n / (total_time / n_blocks))
            
            # Reedsolo - ИСПРАВЛЕНО
            n_err, n_bit_err, total_time = 0, 0, 0
            for _ in range(n_blocks):
                data = np.random.randint(0, 256, self.k).tolist()
                start = time.perf_counter()
                encoded = self.rs_reedsolo.encode(data)
                # encoded уже список байт (0-255), преобразуем в байты
                encoded_bytes = bytes(encoded)
                bits = np.unpackbits(np.array(list(encoded_bytes), dtype=np.uint8))
                received_bits, _ = channel.transmit(bits)
                # ПРЕОБРАЗУЕМ БИТЫ ОБРАТНО В БАЙТЫ для декодера
                received_bytes = bytes(np.packbits(received_bits)[:self.n])
                try:
                    decoded = self.rs_reedsolo.decode(received_bytes)
                    # decoded[0] — восстановленное сообщение
                    if not np.array_equal(np.array(decoded[0]), np.array(data)):
                        n_err += 1
                        n_bit_err += np.sum(np.array(decoded[0]) != np.array(data)) * 8
                except Exception as e:
                    n_err += 1
                    n_bit_err += self.k * 8
                total_time += time.perf_counter() - start
            
            fer = n_err / n_blocks
            ber = n_bit_err / (n_blocks * self.k * 8)
            ci_low, ci_up = calc_ci(fer, n_blocks)
            
            results['reedsolo']['fer'].append(fer)
            results['reedsolo']['ber'].append(ber)
            results['reedsolo']['time'].append(total_time / n_blocks)
            results['reedsolo']['ci_low'].append(ci_low)
            results['reedsolo']['ci_up'].append(ci_up)
            results['reedsolo']['throughput'].append(self.n / (total_time / n_blocks))
        
        
        print("Сравнение FER с доверительными интервалами (95%):")
        print(f"{'p':<12} {'galois FER':<15} {'95% CI galois':<22} {'reedsolo FER':<15} {'95% CI reedsolo':<22}")
        print("-" * 85)
        for i, p in enumerate(p_values):
            print(f"{p:.4f}     {results['galois']['fer'][i]:.6f}     [{results['galois']['ci_low'][i]:.6f}, {results['galois']['ci_up'][i]:.6f}]     {results['reedsolo']['fer'][i]:.6f}     [{results['reedsolo']['ci_low'][i]:.6f}, {results['reedsolo']['ci_up'][i]:.6f}]")
        
        print("Сравнение BER:")
        print(f"{'p':<12} {'galois BER':<15} {'reedsolo BER':<15}")
        print("-" * 42)
        for i, p in enumerate(p_values):
            print(f"{p:.4f}     {results['galois']['ber'][i]:.2e}        {results['reedsolo']['ber'][i]:.2e}")
        
        # Throughput
        thr_g_mean = np.mean(results['galois']['throughput'])
        thr_g_std = np.std(results['galois']['throughput'])
        thr_r_mean = np.mean(results['reedsolo']['throughput'])
        thr_r_std = np.std(results['reedsolo']['throughput'])
        
        print("Производительность:")
        print(f"  galois:   Throughput = {thr_g_mean:.0f} ± {thr_g_std:.0f} символ/сек, Время = {np.mean(results['galois']['time'])*1000:.2f} ± {np.std(results['galois']['time'])*1000:.2f} мс/блок")
        print(f"  reedsolo: Throughput = {thr_r_mean:.0f} ± {thr_r_std:.0f} символ/сек, Время = {np.mean(results['reedsolo']['time'])*1000:.2f} ± {np.std(results['reedsolo']['time'])*1000:.2f} мс/блок")
        print(f"  Ускорение reedsolo относительно galois: {thr_r_mean/thr_g_mean:.2f}x")
        
        return results

# Направление Б

class DirectionB:
    def __init__(self):
        self.GF16 = galois.GF(2**4)
        self.rs_code = galois.ReedSolomon(15, 11, field=self.GF16)
        self.bch_code = galois.BCH(15, 7, field=galois.GF(2))
    
    def test_rs(self, channel, n_blocks):
        fer, ber = 0, 0
        for _ in range(n_blocks):
            data = np.random.randint(0, 16, 11)
            encoded = self.rs_code.encode(self.GF16(data))
            bits = rs_to_bits(encoded)
            received_bits, _ = channel.transmit(bits)
            received_sym = bits_to_rs(received_bits)
            try:
                decoded = self.rs_code.decode(received_sym)
                if not np.array_equal(decoded, self.GF16(data)):
                    fer += 1
                    ber += np.sum(decoded != self.GF16(data)) / 11
            except:
                fer += 1
                ber += 1
        return fer / n_blocks, ber / n_blocks
    
    def test_bch(self, channel, n_blocks):
        fer, ber = 0, 0
        for _ in range(n_blocks):
            data = np.random.randint(0, 2, 7)
            encoded = self.bch_code.encode(data)
            received_bits, _ = channel.transmit(encoded)
            try:
                decoded = self.bch_code.decode(received_bits[:15])
                if not np.array_equal(decoded, data):
                    fer += 1
                    ber += np.sum(decoded != data) / 7
            except:
                fer += 1
                ber += 1
        return fer / n_blocks, ber / n_blocks
    
    def run(self, p_values, n_blocks=100000):
        results = {
            'BSC': {'RS': {'fer': [], 'ber': []}, 'BCH': {'fer': [], 'ber': []}},
            'Burst': {'RS': {'fer': [], 'ber': []}, 'BCH': {'fer': [], 'ber': []}}
        }
        
        print("\n" + "="*70)
        print("Направление Б")
        print("="*70)
        
        for p in tqdm(p_values, desc="Направление Б"):
            # BSC канал
            bsc = BSCChannel(p)
            rs_f, rs_b = self.test_rs(bsc, n_blocks)
            bch_f, bch_b = self.test_bch(bsc, n_blocks)
            results['BSC']['RS']['fer'].append(rs_f)
            results['BSC']['RS']['ber'].append(rs_b)
            results['BSC']['BCH']['fer'].append(bch_f)
            results['BSC']['BCH']['ber'].append(bch_b)
            
            # Burst канал
            burst = BurstChannel(burst_length=4, p_burst=p)
            rs_f, rs_b = self.test_rs(burst, n_blocks)
            bch_f, bch_b = self.test_bch(burst, n_blocks)
            results['Burst']['RS']['fer'].append(rs_f)
            results['Burst']['RS']['ber'].append(rs_b)
            results['Burst']['BCH']['fer'].append(bch_f)
            results['Burst']['BCH']['ber'].append(bch_b)
        
        # BSC канал
        print("BSC КАНАЛ:")
        print(f"{'p':<12} {'FER RS':<15} {'95% CI RS':<22} {'FER BCH':<15} {'95% CI BCH':<22}")
        print("-" * 85)
        for i, p in enumerate(p_values):
            ci_low_rs, ci_up_rs = calc_ci(results['BSC']['RS']['fer'][i], n_blocks)
            ci_low_bch, ci_up_bch = calc_ci(results['BSC']['BCH']['fer'][i], n_blocks)
            print(f"{p:.2e}   {results['BSC']['RS']['fer'][i]:.6f}   [{ci_low_rs:.6f}, {ci_up_rs:.6f}]   {results['BSC']['BCH']['fer'][i]:.6f}   [{ci_low_bch:.6f}, {ci_up_bch:.6f}]")
        
        # Burst канал
        print("BURST КАНАЛ (L=4):")
        print(f"{'p':<12} {'FER RS':<15} {'95% CI RS':<22} {'FER BCH':<15} {'95% CI BCH':<22}")
        print("-" * 85)
        for i, p in enumerate(p_values):
            ci_low_rs, ci_up_rs = calc_ci(results['Burst']['RS']['fer'][i], n_blocks)
            ci_low_bch, ci_up_bch = calc_ci(results['Burst']['BCH']['fer'][i], n_blocks)
            print(f"{p:.2e}   {results['Burst']['RS']['fer'][i]:.6f}   [{ci_low_rs:.6f}, {ci_up_rs:.6f}]   {results['Burst']['BCH']['fer'][i]:.6f}   [{ci_low_bch:.6f}, {ci_up_bch:.6f}]")
        
        # Статистический тест для BSC канала
        fer_rs = np.array(results['BSC']['RS']['fer'])
        fer_bch = np.array(results['BSC']['BCH']['fer'])
        t_stat, p_val = stats.ttest_rel(fer_rs, fer_bch)
        
        print("СТАТИСТИЧЕСКАЯ ПРОВЕРКА (RS vs BCH в BSC канале):")
        print(f"  T-статистика: {t_stat:.4f}")
        print(f"  P-value: {p_val:.4e}")
        if p_val < 0.05:
            print("Вывод: Различия СТАТИСТИЧЕСКИ ЗНАЧИМЫ")
        else:
            print("Вывод: Различия СТАТИСТИЧЕСКИ НЕЗНАЧИМЫ")
        
        # Дополнительный тест для Burst канала
        fer_rs_burst = np.array(results['Burst']['RS']['fer'])
        fer_bch_burst = np.array(results['Burst']['BCH']['fer'])
        t_stat2, p_val2 = stats.ttest_rel(fer_rs_burst, fer_bch_burst)
        
        print(f"СТАТИСТИЧЕСКАЯ ПРОВЕРКА (RS vs BCH в Burst канале):")
        print(f"  T-статистика: {t_stat2:.4f}")
        print(f"  P-value: {p_val2:.4e}")
        if p_val2 < 0.05:
            print("Вывод: Различия СТАТИСТИЧЕСКИ ЗНАЧИМЫ")
        else:
            print("Вывод: Различия СТАТИСТИЧЕСКИ НЕЗНАЧИМЫ")
        
        return results

# Визуализация

def plot_direction_a(results, p_values): 
    _, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # FER с доверительными интервалами
    ax = axes[0]
    ax.semilogy(p_values, results['galois']['fer'], 'o-', label='galois', lw=2, ms=8, color='blue')
    ax.fill_between(p_values, results['galois']['ci_low'], results['galois']['ci_up'], alpha=0.2, color='blue')
    ax.semilogy(p_values, results['reedsolo']['fer'], 's-', label='reedsolo', lw=2, ms=8, color='red')
    ax.fill_between(p_values, results['reedsolo']['ci_low'], results['reedsolo']['ci_up'], alpha=0.2, color='red')
    ax.set_xlabel('Вероятность ошибки p (BSC)', fontsize=12)
    ax.set_ylabel('Frame Error Rate (FER)', fontsize=12)
    ax.set_title('Сравнение FER (95% доверительный интервал)', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_xscale('log')
    
    # BER
    axes[1].semilogy(p_values, results['galois']['ber'], 'o-', label='galois', lw=2, ms=8, color='blue')
    axes[1].semilogy(p_values, results['reedsolo']['ber'], 's-', label='reedsolo', lw=2, ms=8, color='red')
    axes[1].set_xlabel('Вероятность ошибки p (BSC)', fontsize=12)
    axes[1].set_ylabel('Bit Error Rate (BER)', fontsize=12)
    axes[1].set_title('Сравнение BER', fontsize=12)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    axes[1].set_xscale('log')
    
    # Время декодирования
    axes[2].plot(p_values, np.array(results['galois']['time'])*1000, 'o-', label='galois', lw=2, ms=8, color='blue')
    axes[2].plot(p_values, np.array(results['reedsolo']['time'])*1000, 's-', label='reedsolo', lw=2, ms=8, color='red')
    axes[2].set_xlabel('Вероятность ошибки p (BSC)', fontsize=12)
    axes[2].set_ylabel('Время декодирования (мс/блок)', fontsize=12)
    axes[2].set_title('Время декодирования', fontsize=12)
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()
    axes[2].set_xscale('log')
    
    plt.tight_layout()
    plt.savefig('direction_a.png', dpi=150, bbox_inches='tight')
    plt.show()

def plot_direction_b(results, p_values): 
    _, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # BSC FER
    axes[0,0].semilogy(p_values, results['BSC']['RS']['fer'], 'o-', label='RS(15,11,2)', lw=2, ms=8, color='green')
    axes[0,0].semilogy(p_values, results['BSC']['BCH']['fer'], 's-', label='BCH(15,7,2)', lw=2, ms=8, color='orange')
    axes[0,0].set_xlabel('Вероятность ошибки p', fontsize=12)
    axes[0,0].set_ylabel('FER', fontsize=12)
    axes[0,0].set_title('BSC канал - Frame Error Rate', fontsize=12)
    axes[0,0].grid(True, alpha=0.3)
    axes[0,0].legend()
    axes[0,0].set_xscale('log')
    
    # BSC BER
    axes[0,1].semilogy(p_values, results['BSC']['RS']['ber'], 'o-', label='RS(15,11,2)', lw=2, ms=8, color='green')
    axes[0,1].semilogy(p_values, results['BSC']['BCH']['ber'], 's-', label='BCH(15,7,2)', lw=2, ms=8, color='orange')
    axes[0,1].set_xlabel('Вероятность ошибки p', fontsize=12)
    axes[0,1].set_ylabel('BER', fontsize=12)
    axes[0,1].set_title('BSC канал - Bit Error Rate', fontsize=12)
    axes[0,1].grid(True, alpha=0.3)
    axes[0,1].legend()
    axes[0,1].set_xscale('log')
    
    # Burst FER
    axes[1,0].semilogy(p_values, results['Burst']['RS']['fer'], 'o-', label='RS(15,11,2)', lw=2, ms=8, color='green')
    axes[1,0].semilogy(p_values, results['Burst']['BCH']['fer'], 's-', label='BCH(15,7,2)', lw=2, ms=8, color='orange')
    axes[1,0].set_xlabel('Вероятность пакета p (Burst L=4)', fontsize=12)
    axes[1,0].set_ylabel('FER', fontsize=12)
    axes[1,0].set_title('Burst канал - Frame Error Rate', fontsize=12)
    axes[1,0].grid(True, alpha=0.3)
    axes[1,0].legend()
    axes[1,0].set_xscale('log')
    
    # Burst BER
    axes[1,1].semilogy(p_values, results['Burst']['RS']['ber'], 'o-', label='RS(15,11,2)', lw=2, ms=8, color='green')
    axes[1,1].semilogy(p_values, results['Burst']['BCH']['ber'], 's-', label='BCH(15,7,2)', lw=2, ms=8, color='orange')
    axes[1,1].set_xlabel('Вероятность пакета p (Burst L=4)', fontsize=12)
    axes[1,1].set_ylabel('BER', fontsize=12)
    axes[1,1].set_title('Burst канал - Bit Error Rate', fontsize=12)
    axes[1,1].grid(True, alpha=0.3)
    axes[1,1].legend()
    axes[1,1].set_xscale('log')
    
    plt.tight_layout()
    plt.savefig('direction_b.png', dpi=150, bbox_inches='tight')
    plt.show()


def print_conclusions(results_a, results_b, p_values_b):
    print("\n" + "="*70)
    print("ВЫВОДЫ ПО РЕЗУЛЬТАТАМ ЭКСПЕРИМЕНТОВ")
    print("="*70)
    
    print("НАПРАВЛЕНИЕ А:")
    
    fer_g = np.array(results_a['galois']['fer'])
    fer_r = np.array(results_a['reedsolo']['fer'])
    _, p_val = stats.ttest_rel(fer_g, fer_r)
    
    if p_val < 0.05:
        print(f"   Гипотеза А ОТВЕРГАЕТСЯ: Различия статистически значимы (p={p_val:.4f})")
    else:
        print(f"   Гипотеза А ПОДТВЕРЖДАЕТСЯ: Различия статистически незначимы (p={p_val:.4f})")
    
    thr_g = np.mean(255 / np.array(results_a['galois']['time']))
    thr_r = np.mean(255 / np.array(results_a['reedsolo']['time']))

    print(f"   Производительность: galois {thr_g:.0f} vs reedsolo {thr_r:.0f} символ/сек")
    
    print("НАПРАВЛЕНИЕ Б:")
    
    idx_mid = len(p_values_b) // 2
    fer_rs_burst = results_b['Burst']['RS']['fer'][idx_mid]
    fer_bch_burst = results_b['Burst']['BCH']['fer'][idx_mid]
    ratio = fer_bch_burst / fer_rs_burst if fer_rs_burst > 0 else float('inf')
    
    if ratio >= 3:
        print(f"   Гипотеза Б1 ПОДТВЕРЖДАЕТСЯ: При p≈{p_values_b[idx_mid]:.2e} FER BCH в {ratio:.1f}x выше RS")
    else:
        print(f"   Гипотеза Б1 НЕ ПОДТВЕРЖДАЕТСЯ: Преимущество RS = {ratio:.1f}x")
    
    fer_rs_bsc = results_b['BSC']['RS']['fer'][idx_mid]
    fer_rs_burst = results_b['Burst']['RS']['fer'][idx_mid]
    burst_penalty = fer_rs_burst / fer_rs_bsc if fer_rs_bsc > 0 else float('inf')
    
    print(f"   Для RS переход из BSC в Burst увеличивает FER в {burst_penalty:.1f}x")

def main():
    validate_codecs()
    
    N_BLOCKS_A = 100000
    N_BLOCKS_B = 100000
    P_VALUES_A = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
    P_VALUES_B = np.logspace(-3, -1.5, 8)
    
    exp_a = DirectionA()
    results_a = exp_a.run(P_VALUES_A, N_BLOCKS_A)
    plot_direction_a(results_a, P_VALUES_A)
    
    exp_b = DirectionB()
    results_b = exp_b.run(P_VALUES_B, N_BLOCKS_B)
    plot_direction_b(results_b, P_VALUES_B)
    
    print_conclusions(results_a, results_b, P_VALUES_B)

if __name__ == "__main__":
    main()