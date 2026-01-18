import os
import sys
import glob
import warnings
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

# JAX 加速库
import jax
import jax.numpy as jnp
from jax import jit
from functools import partial

# 采样库
try:
    import dynesty
    from dynesty import NestedSampler
    from dynesty import utils as dyfunc
except ImportError:
    print("请安装: pip install dynesty")
    sys.exit(1)

# ==========================================
# 0. 全局配置
# ==========================================
jax.config.update("jax_enable_x64", True)
warnings.filterwarnings("ignore")

# ==========================================
# 1. PARSEC 模拟器 (读取与插值)
# ==========================================
class ParsecGridEmulator:
    def __init__(self, npy_dir, z_filename_pattern="Z_rot*.npy"):
        self.npy_dir = npy_dir
        self.pattern = z_filename_pattern
        # 设定统一的质量网格 (NGC 6791 关注区间)
        self.common_mass = np.linspace(0.6, 2.5, 300)
        
        print(f"\n>>> [Emulator] 初始化 PARSEC 读取器...")
        try:
            self.tensor, self.grid_rots, self.grid_ages = self._build_tensor_from_files()
        except Exception as e:
            print(f"!!! 读取失败: {e}")
            sys.exit(1)
        
        # 转为 JAX Array (放入显存/内存)
        self.tensor_jax = jnp.array(self.tensor)
        self.rots_jax = jnp.array(self.grid_rots)
        self.ages_jax = jnp.array(self.grid_ages)

    def _extract_scalar(self, val):
        return val.item() if isinstance(val, np.ndarray) else val

    def _load_single_npy_to_dict(self, filepath):
        """层层剥离 NPY 结构"""
        raw = np.load(filepath, allow_pickle=True)
        if len(raw) != 2: return None
        
        data_body = raw[1]
        target_content = None
        
        if isinstance(data_body, dict):
            target_content = data_body[list(data_body.keys())[0]]
        elif isinstance(data_body, (list, np.ndarray)):
            target_content = data_body[0]
            
        if not isinstance(target_content, dict) or 'age' not in target_content:
            return None

        ages = target_content['age']
        isos = target_content['iso']
        age_lookup = {}
        
        for i, raw_age in enumerate(ages):
            iso_data = isos[i]
            if len(iso_data) == 0: continue
            
            age_val = self._extract_scalar(raw_age)
            log_age = np.log10(age_val)
            
            try:
                # 兼容可能的列名变体
                df = pd.DataFrame(iso_data)
                # 统一列名映射
                rename_map = {'g': 'G', 'b': 'BP', 'r': 'RP'}
                df = df.rename(columns=rename_map)
                
                # 确保必需列存在
                if 'BP' in df.columns and 'RP' in df.columns:
                    df['BP_RP'] = df['BP'] - df['RP']
                elif 'b' in df.columns and 'r' in df.columns:
                     df['BP_RP'] = df['b'] - df['r']
                
                if 'Mass' in df.columns and 'G' in df.columns and 'BP_RP' in df.columns:
                    age_lookup[log_age] = df[['Mass', 'G', 'BP_RP']]
            except:
                continue
        return age_lookup

    def _build_tensor_from_files(self):
        files = glob.glob(os.path.join(self.npy_dir, self.pattern))
        if not files: raise FileNotFoundError(f"未找到 {self.pattern}")
            
        rot_map = []
        for f in files:
            base = os.path.basename(f)
            try:
                part = base.split('rot')[1]
                rot_str = part.replace('.npy', '')
                rot_val = float(rot_str)
                rot_map.append((rot_val, f))
            except: pass
        
        rot_map.sort(key=lambda x: x[0])
        sorted_rots = [x[0] for x in rot_map]
        sorted_files = [x[1] for x in rot_map]
        print(f"   -> 发现 Rotation 步长: {sorted_rots}")

        baseline_data = self._load_single_npy_to_dict(sorted_files[0])
        all_log_ages = np.array(sorted(baseline_data.keys()))
        mask_age = (all_log_ages > 9.0) & (all_log_ages < 10.0)
        common_log_ages = all_log_ages[mask_age]
        print(f"   -> 截取 Age 范围: {common_log_ages.min():.3f} - {common_log_ages.max():.3f} (N={len(common_log_ages)})")

        tensor_rot_list = []
        for fpath in sorted_files:
            print(f"   -> Processing: {os.path.basename(fpath)}")
            data_dict = self._load_single_npy_to_dict(fpath)
            tensor_age_list = []
            
            for target_age in common_log_ages:
                file_ages = np.array(list(data_dict.keys()))
                closest_idx = np.argmin(np.abs(file_ages - target_age))
                closest_age = file_ages[closest_idx]
                
                track_matrix = np.zeros((len(self.common_mass), 3)) # Default Zero
                
                if abs(closest_age - target_age) < 0.01:
                    df = data_dict[closest_age]
                    m_s = df['Mass'].values
                    g_s = df['G'].values
                    c_s = df['BP_RP'].values
                    
                    # 排序去重
                    srt = np.argsort(m_s)
                    m_s, g_s, c_s = m_s[srt], g_s[srt], c_s[srt]
                    m_u, u_idx = np.unique(m_s, return_index=True)
                    g_u, c_u = g_s[u_idx], c_s[u_idx]
                    
                    if len(m_u) > 5:
                        fg = interp1d(m_u, g_u, bounds_error=False, fill_value=np.nan)
                        fc = interp1d(m_u, c_u, bounds_error=False, fill_value=np.nan)
                        g_new = fg(self.common_mass)
                        c_new = fc(self.common_mass)
                        track_matrix = np.column_stack((self.common_mass, g_new, c_new))
                
                tensor_age_list.append(track_matrix)
            tensor_rot_list.append(np.array(tensor_age_list))
            
        full_tensor = np.array(tensor_rot_list)
        # 填充 NaN 为无效值 (极高的星等)，避免影响似然计算
        full_tensor = np.nan_to_num(full_tensor, nan=99.9)
        return full_tensor, sorted_rots, common_log_ages

# ==========================================
# 2. 观测数据加载 (新增 Prob 筛选)
# ==========================================
def load_obs_data(csv_path):
    print(f"\n>>> [Data] 读取观测数据: {csv_path}")
    df = pd.read_csv(csv_path)
    
    # 1. 统一列名
    if 'BP-RP' not in df.columns:
        if 'BPmag' in df.columns and 'RPmag' in df.columns:
            df['BP-RP'] = df['BPmag'] - df['RPmag']
        elif 'bp_rp' in df.columns:
            df['BP-RP'] = df['bp_rp']
    
    if 'Gmag' not in df.columns and 'phot_g_mean_mag' in df.columns:
        df['Gmag'] = df['phot_g_mean_mag']

    # 2. 筛选成员概率 (Prob > 0.8)
    # 尝试常见的概率列名
    prob_col = None
    for candidate in ['Prob', 'prob', 'probability', 'proba', 'PM_prob']:
        if candidate in df.columns:
            prob_col = candidate
            break
    
    if prob_col:
        print(f"    正在筛选高概率成员 ({prob_col} > 0.8) ...")
        n_before = len(df)
        df = df[df[prob_col] > 0.8]
        print(f"    筛选结果: {n_before} -> {len(df)}")
    else:
        print("    [警告] 未在 CSV 中找到 'Prob' 相关列，跳过成员概率筛选。")

    # 3. 基础质量控制
    mask = (df['Gmag'].between(10, 19)) & (df['BP-RP'].between(0.5, 3.5)&df['is_MS_binary']==False)
    df = df[mask].dropna(subset=['Gmag', 'BP-RP'])
    
    print(f"    最终有效点数 (JAX输入): {len(df)}")
    return jnp.array(df[['BP-RP', 'Gmag']].values)

# ==========================================
# 3. JAX 模型 
# ==========================================
@jit
def get_model_track(theta_phys, tensor_grid, grid_ages, grid_rots):
    log_age, omega = theta_phys
    
    # Age 插值索引
    idx_a = jnp.searchsorted(grid_ages, log_age) - 1
    idx_a = jnp.clip(idx_a, 0, len(grid_ages) - 2)
    wa = (log_age - grid_ages[idx_a]) / (grid_ages[idx_a+1] - grid_ages[idx_a])
    wa = jnp.clip(wa, 0.0, 1.0)
    
    # Rotation 插值索引
    idx_r = jnp.searchsorted(grid_rots, omega) - 1
    idx_r = jnp.clip(idx_r, 0, len(grid_rots) - 2)
    wr = (omega - grid_rots[idx_r]) / (grid_rots[idx_r+1] - grid_rots[idx_r])
    wr = jnp.clip(wr, 0.0, 1.0)
    
    # 四线性插值
    # Tensor: (Rot, Age, Mass, Col)
    c00 = tensor_grid[idx_r, idx_a]     
    c01 = tensor_grid[idx_r, idx_a+1]   
    c10 = tensor_grid[idx_r+1, idx_a]   
    c11 = tensor_grid[idx_r+1, idx_a+1] 
    
    c0 = c00 * (1-wa) + c01 * wa
    c1 = c10 * (1-wa) + c11 * wa
    iso = c0 * (1-wr) + c1 * wr
    
    # 返回: G, BP-RP
    return iso[:, 1], iso[:, 2]

# 【修正处】 static_argnums=(5,) 
# 参数顺序: theta(0), obs(1), tensor(2), ages(3), rots(4), mode(5)<-STATIC
@partial(jit, static_argnums=(5,))
def log_likelihood(theta, obs_data, tensor, ages, rots, mode):
    log_age = theta[0]
    dm = theta[1]
    Av = theta[2]
    
    obs_c = obs_data[:, 0]
    obs_g = obs_data[:, 1]
    sigma2 = 0.05**2 
    
    AG = 0.85 * Av
    E_color = 0.43 * Av
    
    if mode == 'no_rot':
        iso_g, iso_c = get_model_track(jnp.array([log_age, 0.0]), tensor, ages, rots)
        tracks_g = iso_g[None, :] 
        tracks_c = iso_c[None, :]
        weights = jnp.array([1.0])
        
    elif mode == 'rot_mix':
        omega_fast = theta[3]
        f_fast = theta[4]
        g1, c1 = get_model_track(jnp.array([log_age, 0.0]), tensor, ages, rots)
        g2, c2 = get_model_track(jnp.array([log_age, omega_fast]), tensor, ages, rots)
        tracks_g = jnp.stack([g1, g2])
        tracks_c = jnp.stack([c1, c2])
        weights = jnp.array([1.0 - f_fast, f_fast])
        
    # Apply distance/extinction
    models_g = tracks_g + dm + AG
    models_c = tracks_c + E_color
    
    # Vectorized Distance
    diff_g = obs_g[:, None, None] - models_g[None, :, :]
    diff_c = obs_c[:, None, None] - models_c[None, :, :]
    dist_sq = diff_g**2 + diff_c**2 
    
    min_dist_sq = jnp.min(dist_sq, axis=2) 
    prob_comp = jnp.exp(-0.5 * min_dist_sq / sigma2)
    total_prob = jnp.sum(prob_comp * weights[None, :], axis=1)
    
    return jnp.sum(jnp.log(total_prob + 1e-100))

# ==========================================
# 4. Fit Runner
# ==========================================
class FitRunner:
    def __init__(self, obs, emu, mode='no_rot'):
        self.obs = obs
        self.emu = emu
        self.mode = mode
        
    def prior(self, u):
        x = np.array(u)
        # Prior Ranges:
        # Age: 9.4 - 9.7 (narrowed for speed/precision)
        x[0] = 9.4 + u[0] * 0.3
        # DM: 13.0 - 13.6
        x[1] = 13.0 + u[1] * 0.6
        # Av: 0.1 - 0.5
        x[2] = 0.1 + u[2] * 0.4
        
        if self.mode == 'rot_mix':
            # Omega: 0.3 - 0.99
            x[3] = 0.3 + u[3] * 0.69
            # f_fast: 0 - 1
            x[4] = u[4]
        return x
    
    def loglike(self, x):
        return float(log_likelihood(
            jnp.array(x), self.obs, 
            self.emu.tensor_jax, self.emu.ages_jax, self.emu.rots_jax, 
            self.mode
        ))
import matplotlib.pyplot as plt

def plot_physics_check(res_rot, emulator, obs_data):
    # 1. 获取旋转模型的最优参数
    from dynesty import utils as dyfunc
    weights = np.exp(res_rot.logwt - res_rot.logz[-1])
    mean, _ = dyfunc.mean_and_cov(res_rot.samples, weights)
    best_age, best_dm, best_av, best_omega, _ = mean
    
    # 2. 生成理论等时线
    # A: 不旋转 (Omega=0)
    g0, c0 = get_model_track(jnp.array([best_age, 0.0]), emulator.tensor_jax, emulator.ages_jax, emulator.rots_jax)
    # B: 快速旋转 (Omega=best_omega)
    g_rot, c_rot = get_model_track(jnp.array([best_age, best_omega]), emulator.tensor_jax, emulator.ages_jax, emulator.rots_jax)
    
    # 应用距离和消光
    AG = 0.85 * best_av
    E = 0.43 * best_av
    
    # 3. 绘图
    plt.figure(figsize=(10, 8))
    
    # 绘制观测数据 (灰色背景)
    plt.scatter(obs_data[:, 0], obs_data[:, 1], s=1, c='gray', alpha=0.5, label='Obs Data')
    
    # 绘制模型
    plt.plot(c0 + E, g0 + best_dm + AG, 'b-', lw=2, label='No Rot (Slow)')
    plt.plot(c_rot + E, g_rot + best_dm + AG, 'r--', lw=2, label=f'Rot (Omega={best_omega:.2f})')
    
    plt.ylim(19, 13) # 翻转 Y 轴
    plt.xlim(0.8, 2.0)
    plt.xlabel('BP - RP')
    plt.ylabel('Gmag')
    plt.legend()
    plt.title("Physics Check: Rotation mainly affects MSTO, not LMS")
    
    plt.savefig("check_physics.png", dpi=150)
    plt.show()

# 在主程序运行完后调用


# ==========================================
# 5. 主程序
# ==========================================
if __name__ == "__main__":
    
    # --- 修改配置 ---
    # PARSEC .npy 目录
    NPY_FOLDER = '/Users/chihuanbin/Documents/apjl_v5/PARSEC_ISO' 
    # 观测数据 (必须包含 Prob/probability 列)
    OBS_FILE = '/Users/chihuanbin/Documents/apjl_v5/ngc6791_MS_binaries_G17.4.csv'
    
    # 1. 初始化
    emulator = ParsecGridEmulator(NPY_FOLDER)
    obs_data = jax.device_put(load_obs_data(OBS_FILE))
    
    print("\n" + "="*50)
    print("  开始 Dynesty 贝叶斯推断")
    print("="*50)
    
    # 2. 模型A (无旋转)
    print("\n>>> Running Model A: No Rotation ...")
    runner_A = FitRunner(obs_data, emulator, mode='no_rot')
    sampler_A = NestedSampler(runner_A.loglike, runner_A.prior, ndim=3, 
                              nlive=500, bound='multi', sample='rwalk')
    sampler_A.run_nested(dlogz=0.1)
    res_A = sampler_A.results
    lnz_A = res_A.logz[-1]
    
    # 3. 模型B (旋转混合)
    print("\n>>> Running Model B: Rotation Mixture ...")
    runner_B = FitRunner(obs_data, emulator, mode='rot_mix')
    sampler_B = NestedSampler(runner_B.loglike, runner_B.prior, ndim=5, 
                              nlive=500, bound='multi', sample='rwalk')
    sampler_B.run_nested(dlogz=0.1)
    res_B = sampler_B.results
    lnz_B = res_B.logz[-1]
    
    # 4. 结果
    bayes_factor = lnz_B - lnz_A
    print("\n" + "="*50)
    print("  FINAL RESULTS")
    print("="*50)
    print(f"LogZ (No Rot)   : {lnz_A:.2f}")
    print(f"LogZ (Rot Mix)  : {lnz_B:.2f}")
    print(f"Bayes Factor    : {bayes_factor:.2f}")
    
    if bayes_factor > 5:
        print(">>> 结论: 强有力的证据支持存在旋转恒星。")
    elif bayes_factor < -5:
        print(">>> 结论: 不支持旋转模型。")
    else:
        print(">>> 结论: 结果如果不显著。")
        
    weights = np.exp(res_B.logwt - res_B.logz[-1])
    mean, cov = dyfunc.mean_and_cov(res_B.samples, weights)
    print("\nRot Model Params:")
    print(f"  Omega  : {mean[3]:.3f} +/- {np.sqrt(cov[3,3]):.3f}")
    print(f"  f_fast : {mean[4]:.3f} +/- {np.sqrt(cov[4,4]):.3f}")
    plot_physics_check(res_B, emulator, obs_data) # 验证排除化学丰度弥散作为 MSTO 展宽的主要原因