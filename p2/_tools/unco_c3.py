"""unco_c3.py - Subset-consistency (C3) cho Flex-MoE (UnCo-MoE bản C3) và dùng chung cho MLP.

Với mỗi subject có >= 2 modality quan sát (O), lấy ngẫu nhiên một TẬP CON THẬT SỰ, KHÔNG RỖNG S ⊂ O
(mỗi modality giữ với xác suất p_keep), rồi:
    L_C3 = lam1 * CE(f(S), y) + lam2 * KL( sg[p(O)] || p(S) ) (+ gate loss của lần forward S với Flex-MoE)
Modality bị che đi được xử lý Y HỆT thiếu tự nhiên: cờ observed = 0 và (Flex-MoE) embedding lấy từ bank
missing_embeds theo chỉ số tổ hợp modality của S (cùng hàm get_modality_combinations như data.py).

Cấu hình bằng biến môi trường (patch_main_c3.py đọc):
    UNCO_C3=1  UNCO_LAM1=1.0  UNCO_LAM2=0.5  UNCO_PKEEP=0.5
"""
import os
import torch
import torch.nn.functional as F

LETTER = {'image': 'I', 'genomic': 'G', 'clinical': 'C', 'biospecimen': 'B'}


def cfg():
    e = os.environ
    return dict(lam1=float(e.get('UNCO_LAM1', 1.0)), lam2=float(e.get('UNCO_LAM2', 0.5)),
                p_keep=float(e.get('UNCO_PKEEP', 0.5)))


def sample_subsets(obs, p_keep, max_tries=20):
    """obs: (B, M) bool. Trả (sub, eligible): sub ⊂ obs thật sự, không rỗng, cho hàng eligible (>= 2 quan sát)."""
    eligible = obs.sum(1) >= 2
    sub = obs.clone()
    todo = eligible.clone()
    for _ in range(max_tries):
        if not todo.any():
            break
        keep = (torch.rand(obs.shape, device=obs.device) < p_keep) & obs
        ok = (keep.sum(1) > 0) & (keep.sum(1) < obs.sum(1))
        upd = todo & ok
        sub[upd] = keep[upd]
        todo = todo & ~ok
    if todo.any():  # hiếm: bỏ đúng 1 modality quan sát ngẫu nhiên
        for i in torch.where(todo)[0]:
            idx = torch.where(obs[i])[0]
            drop = idx[torch.randint(len(idx), (1,), device=obs.device)]
            sub[i] = obs[i]
            sub[i, drop] = False
    return sub, eligible


def comb_lookup(mod_names, combination_to_index, device):
    """Bảng tra: bitmask (theo thứ tự mod_names) -> chỉ số tổ hợp như data.get_modality_combinations."""
    M = len(mod_names)
    lut = torch.full((2 ** M,), -1, dtype=torch.long)
    for b in range(1, 2 ** M):
        key = ''.join(sorted(LETTER[mod_names[j]] for j in range(M) if b >> j & 1))
        lut[b] = combination_to_index.get(key, -1)
    return lut.to(device)


class Stats:
    def __init__(self):
        self.reset()

    def reset(self):
        self.n = 0; self.ce_s = 0.0; self.kl = 0.0; self.frac = 0.0; self.drop = 0.0

    def add(self, ce_s, kl, frac, drop):
        self.n += 1; self.ce_s += ce_s; self.kl += kl; self.frac += frac; self.drop += drop

    def line(self):
        n = max(self.n, 1)
        s = (f'[C3] CE_S {self.ce_s / n:.3f} KL {self.kl / n:.4f} | tỷ lệ subject tham gia {self.frac / n:.2f} '
             f'| số modality bị che TB {self.drop / n:.2f}')
        self.reset()
        return s


STATS = Stats()
_LUT = {}


def forward_subset(args, batch_samples, sub, mcs, rows, encoder_dict, modality_dict, missing_embeds,
                   fusion_model, device):
    """Forward Flex-MoE trên hàng `rows` với mặt nạ `sub` (B, M theo thứ tự batch_samples) và chỉ số tổ hợp `mcs`.
    Sao chép đúng vòng lặp encode của run_epoch gốc (main.py): modality vắng lấy từ bank missing_embeds."""
    fusion_input = []
    for j, (modality, samples) in enumerate(batch_samples.items()):
        s = samples[rows]
        mask = sub[rows, j]
        enc = torch.zeros((s.shape[0], args.num_patches, args.hidden_dim), device=device)
        if mask.sum() > 0:
            enc[mask] = encoder_dict[modality](s[mask])
        if (~mask).sum() > 0:
            enc[~mask] = missing_embeds[mcs[rows][~mask], modality_dict[modality]]
        fusion_input.append(enc)
    return fusion_model(*fusion_input, expert_indices=mcs[rows])


def flexmoe_c3_loss(args, batch_samples, batch_labels, batch_observed, logits_O, encoder_dict, modality_dict,
                    missing_embeds, fusion_model, criterion, device, gate_loss_weight, combination_to_index):
    """Gọi trong run_epoch (huấn luyện), SAU khi đã lấy gate loss của lần forward O."""
    c = cfg()
    mods = list(batch_samples.keys())
    cols = [modality_dict[m] for m in mods]
    obs = batch_observed[:, cols].bool()
    sub, elig = sample_subsets(obs, c['p_keep'])
    if not elig.any():
        return logits_O.new_zeros(())
    key = tuple(mods)
    if key not in _LUT:
        _LUT[key] = comb_lookup(mods, combination_to_index, device)
    bits = (sub.long() * (2 ** torch.arange(len(mods), device=device))).sum(1)
    mcs_S = _LUT[key][bits]
    r = torch.where(elig)[0]
    assert (mcs_S[r] >= 0).all(), 'tổ hợp con không có trong combination_to_index'
    logits_S = forward_subset(args, batch_samples, sub, mcs_S, r, encoder_dict, modality_dict, missing_embeds,
                              fusion_model, device)
    gate_S = fusion_model.gate_loss()
    ce_S = criterion(logits_S, batch_labels[r])
    kl = F.kl_div(F.log_softmax(logits_S, -1), F.softmax(logits_O[r].detach(), -1), reduction='batchmean')
    STATS.add(float(ce_S), float(kl), float(elig.float().mean()), float((obs[r].sum(1) - sub[r].sum(1)).float().mean()))
    return c['lam1'] * ce_S + c['lam2'] * kl + gate_loss_weight * gate_S
