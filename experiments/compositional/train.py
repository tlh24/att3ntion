import numpy as np
import argparse
import inspect
import json
import random
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.amp import autocast
import torch.nn.functional as F
import sys
import pdb
from pathlib import Path
current_script_path = Path(__file__).resolve()
script_dir = str(current_script_path.parent)
project_root = str(current_script_path.parent.parent.parent)
for d in [script_dir, project_root]:
    if d not in sys.path:
        sys.path.insert(0, d)

LOSSLOG_DIR = current_script_path.parent / "losslogs"

from att3ntion import (
	_HypergraphAttentionNaive,
	_GraphAttentionNaive,
	PolyAttention,
	SelfAttention,
	QuickGELU,
)

_cuda_kernels_available = False
try:
	from att3ntion import HypergraphAttention
	_cuda_kernels_available = True
except (ImportError, OSError):
	HypergraphAttention = None


class _HypergraphCudaWrapper(nn.Module):
	def __init__(self, d_model, n_heads, head_subspaces=True, **kwargs):
		super().__init__()
		if not _cuda_kernels_available:
			raise RuntimeError(
				"CUDA HypergraphAttention kernels are not built; "
				"use attn_impl='hypergraph' for naive PyTorch."
			)
		assert head_subspaces, "CUDA HypergraphAttention only supports head_subspaces=True"
		self.d_model = d_model
		self.n_heads = n_heads
		self.inner = HypergraphAttention(d_model, n_heads, scatter=kwargs.get('scatter', False))

	def forward(self, x, rotary_emb, mask=None):
		assert rotary_emb is None, "to consider later: CUDA HypergraphAttention does not support rotary embeddings"
		return self.inner(x, mask=mask)

	def calcFlops(self, x):
		bs, ntok, d_model = x.shape
		f = 0.0
		f += 3 * bs * ntok * d_model**2 * self.n_heads * d_model
		f += 3 * bs * ntok * d_model**2 * self.n_heads * d_model * 2
		f += bs * self.n_heads * ntok**3 * d_model * 2
		f += bs * self.n_heads * ntok**3 * 2 * 3
		f += bs * self.n_heads * ntok**3 * d_model * 3
		f += bs * self.n_heads * ntok**3 * d_model * 3 * 3
		f += bs * self.n_heads * ntok * d_model * (6 + 6)
		f += bs * self.n_heads * ntok * d_model**2
		return f
from gen_data_comp import genData3, genData4, genData7
sys.path.insert(0, str(current_script_path.parent.parent / 'match3'))
from comp_task import genData8, genData8Split, M_NUMBER
from functools import partial


class SwiGLU(nn.Module):
	"""
	Swish Gated Linear Units based Feed-Forward Network.
	"""
	def __init__(self, in_features, hidden_features, out_features):
		super().__init__()
		self.w1 = nn.Linear(in_features, hidden_features)
		self.w2 = nn.Linear(in_features, hidden_features)
		self.w3 = nn.Linear(hidden_features, out_features)

	def forward(self, x):
		return self.w3(F.silu(self.w1(x)) * self.w2(x))

class SimpleCompModel(nn.Module):
	"""Model with hypergraph attention layer."""
	def __init__(self, input_dim:int, hidden_dim:int, num_heads:int, n_layers:int, attn_impl:str='', n_recurse:int=1, causal:bool=True, pad_channel=None, raw_vocab:int=0):
		super().__init__()
		self.input_dim = input_dim
		self.raw_vocab = raw_vocab
		if raw_vocab:
			# raw tokens: a learned token table instead of hand-built features. No
			# position table: match3 is permutation-invariant, and an unseen
			# position row would confound the length-36 test split.
			self.tok_embed = nn.Embedding(raw_vocab, hidden_dim)
		else:
			self.embedding_proj = nn.Linear(self.input_dim, hidden_dim)
		self.attn_impl = attn_impl
		self.n_recurse = n_recurse
		self.d_model = hidden_dim
		self.causal = causal
		self.pad_channel = pad_channel

		self.repeated_layers = nn.ModuleList()
		for _ in range(n_layers):
			if attn_impl == "hypergraph":
				attention_layer = _HypergraphAttentionNaive(hidden_dim, num_heads, head_subspaces=True, scatter=False)
			elif attn_impl == "hypergraph_1g":
				attention_layer = _HypergraphAttentionNaive(hidden_dim, num_heads, head_subspaces=True, single_gather=True)
			elif attn_impl == "hypergraph_scatter":
				attention_layer = _HypergraphAttentionNaive(hidden_dim, num_heads, head_subspaces=True, scatter=True)
			elif attn_impl == "hypergraph_cuda":
				attention_layer = _HypergraphCudaWrapper(hidden_dim, num_heads, head_subspaces=True)
			elif attn_impl == "hypergraph_cuda_scatter":
				attention_layer = _HypergraphCudaWrapper(hidden_dim, num_heads, head_subspaces=True, scatter=True)
			elif attn_impl == "tree":
				attention_layer = PolyAttention(hidden_dim, num_heads, head_subspaces=True, polynomial="tree")
			elif attn_impl == "strassen":
				attention_layer = PolyAttention(hidden_dim, num_heads, head_subspaces=True, polynomial="strassen")
			elif attn_impl == "tensor":
				attention_layer = PolyAttention(hidden_dim, num_heads, head_subspaces=True, polynomial="tensor")
			elif attn_impl == "tensor_ens3":
				attention_layer = PolyAttention(hidden_dim, num_heads, head_subspaces=True, polynomial="tensor", n_ensemble=3)
			elif attn_impl == "standard":
				attention_layer = SelfAttention(hidden_dim, num_heads, head_subspaces=True)
			elif attn_impl == "graph":
				attention_layer = _GraphAttentionNaive(hidden_dim, num_heads, head_subspaces=True)
			else:
				raise ValueError(f"Unsupported attn_impl: {attn_impl!r}")

			norm1_layer = nn.RMSNorm(hidden_dim) # was LayerNorm
			norm2_layer = nn.RMSNorm(hidden_dim)
			# norm1_layer = nn.LayerNorm(hidden_dim)
			# norm2_layer = nn.LayerNorm(hidden_dim)
			if True:
				ffn_layer = nn.Sequential(
					nn.Linear(hidden_dim, 3 * hidden_dim),
					nn.ReLU(),
					nn.Linear(3 * hidden_dim, hidden_dim)
				)
			else:
				ffn_layer = SwiGLU(hidden_dim, 2*hidden_dim, hidden_dim)
				# keep the same number of parameters.

			self.repeated_layers.append(
				nn.ModuleDict({
						'attention': attention_layer,
						'norm1': norm1_layer,
						'ffn': ffn_layer,
						'norm2': norm2_layer,
				})
				)
		self.output_proj = nn.Linear(hidden_dim, self.input_dim)
		self.gelu = QuickGELU()
		
	def buildMask(self, x):
		"""Which (query, key) pairs each attention layer may use.

		Causal tasks keep the 2D lower-triangular mask they always had. Match3
		is bidirectional but padded, so validity comes from an occupancy
		channel in the input and the mask becomes per-example [B, N, N].
		None means every position attends to every position.
		"""
		bs, ntok, _ = x.shape
		mask = None
		if self.causal:
			mask = torch.tril(torch.ones(ntok, ntok, device=x.device, dtype=torch.bool))
		if self.pad_channel is not None:
			keep = x[:, :, self.pad_channel] > 0.5
			keep = keep[:, None, :].expand(bs, ntok, ntok)
			mask = keep if mask is None else (mask[None, :, :] & keep)
		return mask

	def embed(self, x):
		if self.raw_vocab:
			return self.tok_embed(x[:, :, 1].long())
		return self.embedding_proj(x)

	def forward(self, x, b):
		# # skip = b % (self.n_recurse)
		bs, ntok, d_model = x.shape
		mask = self.buildMask(x)
		skip = 0
		if skip > 0:
			with torch.no_grad():
				x = self.embed(x)
		else:
			x = self.embed(x)
		for r in range(self.n_recurse):
			if r < skip:
				with torch.no_grad():
					for layer_block in self.repeated_layers:
						# attn_output = layer_block['attention'](x, self.rotary_emb)
						xn = layer_block['norm1'](x) # PreNorm
						attn_output = layer_block['attention'](xn, None, mask)
						x = x + attn_output
						xn = layer_block['norm2'](x)
						ffn_output = layer_block['ffn'](xn)
						x = x + ffn_output
			else:
				for layer_block in self.repeated_layers:
					# attn_output = layer_block['attention'](x, self.rotary_emb)
					xn = layer_block['norm1'](x)
					attn_output = layer_block['attention'](xn, None, mask)
					x = x + attn_output
					xn = layer_block['norm2'](x)
					ffn_output = layer_block['ffn'](xn)
					x = x + ffn_output
					# attn_output = layer_block['attention'](x, None)
					# x = layer_block['norm1'](x + attn_output)
					# ffn_output = layer_block['ffn'](x)
					# x = layer_block['norm2'](x + ffn_output)
		
		return self.output_proj(x)

	def save_model(self, path: str):
		"""Saves the model's configuration and state dictionary."""
		torch.save(self.state_dict(), path)
		print(f"saved model to {path}")

	def load_model(self, path: str, device):
		"""Loads a model from a file."""
		checkpoint = torch.load(path, map_location=device)
		self.load_state_dict(checkpoint)
		self.to(device)
		self.eval() # Set to evaluation mode by default
		return

	def printParamCount(self):
		trainable_params = sum(
			p.numel() for p in self.parameters() if p.requires_grad
		)
		print(f"SimpleCompModel {self.attn_impl}: number of model parameters:{trainable_params/1e6}M")

	def calcFlops(self, x):
		bs, ntok, d_model = x.shape
		f = 2 * bs * ntok * self.input_dim * self.d_model # embedding proj
		for r in range(self.n_recurse):
			for layer_block in self.repeated_layers:
				f += layer_block['attention'].calcFlops(x)
				f += bs * ntok * self.d_model * 10 # RMSNorm 1
				f += 4 * bs * ntok * self.d_model * 3 * self.d_model # ffn matmuls
				f += bs * ntok * 3 * self.d_model # relu
				f += bs * ntok * self.d_model * 10 # RMSNorm 2
		f += 2 * bs * ntok * self.d_model * self.input_dim # output proj
		return f

	def calcAttnFlops(self, x):
		f = 0
		for r in range(self.n_recurse):
			for layer_block in self.repeated_layers:
				f += layer_block['attention'].calcFlops(x)
		return f

	def countParams(self):
		total = sum(p.numel() for p in self.parameters() if p.requires_grad)
		attn = sum(
			p.numel()
			for layer_block in self.repeated_layers
			for p in layer_block['attention'].parameters()
			if p.requires_grad
		)
		return total, attn

	def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
		# this is from nanoGPT!
		# start with all of the candidate parameters
		param_dict = {pn: p for pn, p in self.named_parameters()}
		# filter out those that do not require grad
		param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
		# create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
		# i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
		decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
		nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
		optim_groups = [
			{'params': decay_params, 'weight_decay': weight_decay},
			{'params': nodecay_params, 'weight_decay': 0.0}
		]
		num_decay_params = sum(p.numel() for p in decay_params)
		num_nodecay_params = sum(p.numel() for p in nodecay_params)
		print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
		print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
		# Create AdamW optimizer and use the fused version if it is available
		fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
		use_fused = fused_available and device_type == 'cuda'
		extra_args = dict(fused=True) if use_fused else dict()
		extra_args = {**extra_args, 'amsgrad': False}
		optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
		# optimizer = torch.optim.NAdam(optim_groups, lr=learning_rate)
		print(f"using fused AdamW: {use_fused}")

		return optimizer


def calcLoss(task, pred, targets):
	n_correct = 0
	n_possible = 0
	bs = pred.shape[0]
	ntok = pred.shape[1]
	if task == 3:
		# mod arithmetic with pointer args
		value_targets = torch.argmax(targets[:,-1,5:40], axis=-1)
		loss = F.cross_entropy( pred[:,-1,5:40], value_targets)
		with torch.no_grad():
			n_correct = torch.sum(torch.argmax(pred[:,-1,5:40], axis=-1) == value_targets).item()
			n_possible = pred.shape[0]
	if task == 4:
		# can it calculate the parse-tree pointers?
		loss = F.mse_loss(pred[:,:,-16:], targets[:,:,-16:])
		value_targets = torch.argmax(targets[:,:,5:40], axis=-1)
		loss += 0.01* F.cross_entropy( \
			pred[:,:,5:40].permute(0,2,1), value_targets)
		with torch.no_grad():
			n_correct = torch.sum(torch.argmax(pred[:,:,5:40], axis=-1) == value_targets).item()
			n_possible = pred.shape[0] * pred.shape[1]
	if task == 8:
		# match3: per-token binary label, occupancy in channel 0.
		occupied = targets[:,:,0]
		logits = pred[:,:,1]
		label = targets[:,:,1]
		celoss = F.binary_cross_entropy_with_logits(logits, label, reduction='none')
		loss = torch.sum(celoss * occupied) / torch.clamp(occupied.sum(), min=1.0)
		with torch.no_grad():
			n_correct = torch.sum(((logits > 0) == (label > 0.5)) * occupied).item()
			n_possible = occupied.sum().item()
	if task == 7:
		value_targets = torch.argmax(targets[:,:,1:32], axis=2)
		# posenc & pointer loss
		loss = torch.sum(F.mse_loss(pred[:,:,32:], targets[:,:,32:], reduction='none') * targets[:,:,0].unsqueeze(-1))
		# value and op loss
		celoss = F.cross_entropy( \
			pred[:,:,1:32].permute(0,2,1), value_targets, reduction='none')
		loss += torch.sum(celoss * targets[:,:,0])
		# permute is to work with pytorch's cross-entropy calc
		# for both, mask off unused tokens
		loss += F.mse_loss(pred[:,:,0], targets[:,:,0]) # occupied flag
		with torch.no_grad():
			n_correct = torch.sum( \
				(torch.argmax(pred[:,:,1:32], axis=2) == value_targets) \
					* targets[:,:,0] ).item()
			n_possible = torch.sum( targets[:,:,0] ).item()
	return loss, n_correct, n_possible

def evaluate(model, xs, ys, task, device, dtype, no_amp, batch_size):
	model.eval()
	total_loss, n_batches, correct, total = 0.0, 0, 0, 0
	with torch.no_grad():
		for i in range(0, xs.shape[0], batch_size):
			inputs = xs[i:i+batch_size].to(device=device, dtype=dtype)
			targets = ys[i:i+batch_size].to(device=device, dtype=dtype)
			if no_amp:
				pred = model(inputs, 0)
				loss, n_correct, n_possible = calcLoss(task, pred, targets)
			else:
				with autocast('cuda', dtype=torch.bfloat16):
					pred = model(inputs, 0)
					loss, n_correct, n_possible = calcLoss(task, pred, targets)
			total_loss += loss.item()
			n_batches += 1
			correct += n_correct
			total += n_possible
	model.train()
	return total_loss / max(n_batches, 1), 100.0 * correct / max(total, 1)


def setGlobalSeed(seed: int):
	torch.manual_seed(seed)
	np.random.seed(seed)
	random.seed(seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(seed)


def trainModel(num_epochs, batch_size, hidden_dim, num_heads, device, attn_impl="", log_name="", save_model=False, task=3, replicate=1, no_amp=False, n_layers_override=None, tag="", eval_every=0, eval_batches=64, embed="theoretical"):
	if device == 'auto':
		if torch.cuda.is_available():
			device = torch.device('cuda')
		else:
			device = torch.device('cpu')
	else:
		device = torch.device(device)
	
	print(f"Using device: {device}")

	seed = 1000 * task + replicate
	setGlobalSeed(seed)
	print(f"Seed: {seed}  (task={task}, replicate={replicate})")

	if task == 3:
		gen_func = genData3
		nsamples = 1500
	if task == 4:
		gen_func = genData4
		nsamples = 1000
	if task == 7:
		gen_func = genData7
		nsamples = 6000 # longer to allow graph attention to converge.
	if task == 8:
		# match3 is a fixed cached split; 0 asks for all of it.
		gen_func = partial(genData8, embed=embed)
		nsamples = 0

	x, y = gen_func(batch_size * nsamples, do_print=False)
	x_v, y_v = gen_func(batch_size * nsamples, do_print=False, validation=True)

	dataset = TensorDataset(torch.tensor(x), torch.tensor(y))
	train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

	dataset_v = TensorDataset(torch.tensor(x_v), torch.tensor(y_v))
	loader_v = DataLoader(dataset_v, batch_size=batch_size, shuffle=True)

	input_dim = x.shape[2]
	ntok = x.shape[1]

	is_3way = attn_impl in (
		"hypergraph", "hypergraph_1g", "hypergraph_scatter",
		"hypergraph_cuda", "hypergraph_cuda_scatter",
		"tree", "strassen", "tensor", "tensor_ens3",
	)
	if is_3way:
		n_layers = 3
	else:
		n_layers = 6 # match the number of parameters and (approx) model complexity.  (But not flops, of course!)
	n_recurse = 1

	if task == 4:
		n_recurse = 5
		if is_3way:
			n_layers = 2
		else:
			n_layers = 4 # Positive control: these converge at the same rate.

	causal = task != 8
	pad_channel = 0 if task == 8 else None
	if task == 8:
		# 1 layer is the depth the separation is proved at; --layers varies it.
		n_layers = 1

	if n_layers_override is not None:
		n_layers = n_layers_override

	dtype = torch.float32
	raw_vocab = M_NUMBER + 1 if embed == "raw" else 0
	model = SimpleCompModel(input_dim, hidden_dim, num_heads, n_layers=n_layers, attn_impl=attn_impl, n_recurse=n_recurse, causal=causal, pad_channel=pad_channel, raw_vocab=raw_vocab).to(device=device, dtype=dtype)
	if save_model:
		try:
			model.load_model(f"comp_model_{attn_impl}_r{replicate}.pt", device)
		except:
			print("train_model1: could not load the saved model weights")
	# from nanogpt:
	learning_rate = 6e-4 # max learning rate
	weight_decay = 1e-2 # karpathy 1e-1, default 1e-2
	beta1 = 0.9 # default 0.9, both.
	beta2 = 0.95 # karpathy 0.95, default 0.999
	# optimizer = model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2), 'cuda')
	optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, amsgrad=True)
	model.printParamCount()
	# model = torch.compile(model, backend="eager") # mode="max-autotune"

	if no_amp:
		print("--- Running in full fp32 ---")
	else:
		print("--- Running with Torch automatic mixed precision (fp32 weights) ---")

	nam = {
		"hypergraph": "hg",
		"hypergraph_1g": "hg1g",
		"hypergraph_scatter": "hgs",
		"hypergraph_cuda": "hgc",
		"hypergraph_cuda_scatter": "hgcs",
		"graph": "g",
		"tree": "tree",
		"strassen": "strassen",
		"tensor": "tensor",
		"tensor_ens3": "tensor3",
		"standard": "standard",
	}.get(attn_impl)
	if tag:
		nam = tag
	LOSSLOG_DIR.mkdir(parents=True, exist_ok=True)
	losslog_path = LOSSLOG_DIR / f'losslog_{nam}_t{task}_{log_name}_r{replicate}.txt'
	fd_losslog = open(losslog_path, 'w')
	print(f"writing loss log to {losslog_path}")

	n_eval = min(x_v.shape[0], eval_batches * batch_size)
	eval_x = torch.tensor(x_v[:n_eval])
	eval_y = torch.tensor(y_v[:n_eval])
	metrics_path = LOSSLOG_DIR / f'metrics_{nam}_t{task}_{log_name}_r{replicate}.csv'
	fd_metrics = open(metrics_path, 'w')
	# match3 val is 98% permutations of training sequences; val_clean (same
	# lengths, generated from scratch) is the honest in-distribution number and
	# test / test_above (length 29 / 36) measure length generalization.
	test_sets = {}
	if task == 8:
		for split in ("val_clean", "test", "test_above"):
			tx, ty = genData8Split(split, embed=embed)
			test_sets[split] = (torch.tensor(tx), torch.tensor(ty))
	def test_accs():
		return [evaluate(model, tx, ty, task, device, dtype, no_amp, batch_size)[1]
				for tx, ty in test_sets.values()]
	fd_metrics.write("step,epoch,tokens,train_loss,val_loss,val_acc,train_seconds"
					 + "".join(f",{k}_acc" for k in test_sets) + "\n")
	eval_rows = []
	total_params, attn_params = model.countParams()
	train_seconds = 0.0

	print("\ntrain_model1 started...")
	uu = 0
	for epoch in range(num_epochs):
		model.train()
		total_loss = 0
		correct_ops = 0
		correct_vals = 0
		total = 0

		start_event = torch.cuda.Event(enable_timing=True)
		end_event = torch.cuda.Event(enable_timing=True)
		t_step = time.perf_counter()

		for batch_indx, (inputs_np,outputs_np) in enumerate(train_loader):
			inputs = inputs_np.to(device=device, dtype=dtype)
			targets = outputs_np.to(device=device, dtype=dtype)

			if batch_indx % 100 == 0:
				start_event.record()
			optimizer.zero_grad()

			if no_amp:
				pred = model(inputs, batch_indx)
				loss, n_correct, n_possible = calcLoss(task, pred, targets)
			else:
				with autocast('cuda', dtype=torch.bfloat16):
					pred = model(inputs, batch_indx)
					loss, n_correct, n_possible = calcLoss(task, pred, targets)
			correct_vals += n_correct

			loss.backward()
			torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
			optimizer.step()

			lloss = loss.detach().cpu().item()
			fd_losslog.write(f"{uu}\t{lloss}\t0.0\n")
			uu += 1

			total_loss += loss.item()
			total += n_possible

			if eval_every > 0 and uu % eval_every == 0:
				if device.type == 'cuda':
					torch.cuda.synchronize()
				train_seconds += time.perf_counter() - t_step
				val_loss, val_acc = evaluate(model, eval_x, eval_y, task, device, dtype, no_amp, batch_size)
				eval_rows.append((uu, val_acc))
				fd_metrics.write(f"{uu},{epoch},{uu * batch_size * ntok},{lloss},{val_loss},{val_acc},{train_seconds}"
								 + "".join(f",{a}" for a in test_accs()) + "\n")
				fd_metrics.flush()
				t_step = time.perf_counter()

			if batch_indx % 200 == 0:
				end_event.record()
				torch.cuda.synchronize()
				amp_time = start_event.elapsed_time(end_event)
				print("batch time:", amp_time, "ms")
				fd_losslog.flush()

		# plot the inputs / outputs
		if epoch == (num_epochs-1) and False:
			fig,axs = plt.subplots(2, 4, figsize=(13,10))
			def mangle(t):
				return t.detach().cpu().squeeze().float().numpy()
			def plot(r, c, t, blank=False):
				g = mangle(t)
				if task == 4 and blank: # mask areas with no loss
					g[:,:5] = 0
					mx = np.max(g[:,5:40], axis=-1)
					mx = np.expand_dims(mx, -1)
					g[:,5:40] = g[:,5:40] / (mx+1)
				im = axs[r,c].imshow( g.T )
				plt.colorbar(im, ax=axs[r,c])

			for j in range(2):
				plot(j,0, inputs[j,...])
				plot(j,1, targets[j,...])
				plot(j,2, pred[j,...], True)
				plot(j,3, pred[j,...] - targets[j,...], True)

				axs[j,0].set_title('input')
				axs[j,1].set_title('target')
				axs[j,2].set_title('pred')
				axs[j,3].set_title('err')
			plt.show()
		
		if device.type == 'cuda':
			torch.cuda.synchronize()
		train_seconds += time.perf_counter() - t_step

		avg_loss = total_loss / len(train_loader)
		train_accuracy = 100 * correct_vals / total
		print(f'Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}, Result Acc: {train_accuracy:.2f}%')

		if save_model:
			# save after each epoch
			model.save_model(f"comp_model_{attn_impl}_r{replicate}.pt")

	fd_losslog.flush()
	# validation!
	total_loss = 0
	correct_vals = 0
	total = 0
	with torch.no_grad():
		for batch_indx, (inputs_np,outputs_np) in enumerate(loader_v):
			inputs = inputs_np.to(device=device, dtype=dtype)
			targets = outputs_np.to(device=device, dtype=dtype)

			if batch_indx % 100 == 0:
				start_event.record()

			if no_amp:
				pred = model(inputs, 0)
				loss, n_correct, n_possible = calcLoss(task, pred, targets)
			else:
				with autocast('cuda', dtype=torch.bfloat16):
					pred = model(inputs, 0)
					loss, n_correct, n_possible = calcLoss(task, pred, targets)
			correct_vals += n_correct

			total += n_possible

			if batch_indx % 200 == 0:
				end_event.record()
				torch.cuda.synchronize()
				amp_time = start_event.elapsed_time(end_event)
				f = model.calcFlops(inputs)
				print("batch time:", amp_time, "ms")
				print(f"{(f/1e9) / (amp_time / 1000.0)} GFlops approx")
				fd_losslog.flush()

			lloss = loss.detach().cpu().item()
			fd_losslog.write(f"{uu}\t{lloss}\t0.0\n")
			uu += 1

			total_loss += loss.item() #this forces cpu-gpu sync each batch, which is slow so do only if needed 

		avg_loss = total_loss / len(loader_v) 
		val_accuracy = 100 * correct_vals / total
		print(f'Validation Loss: {avg_loss:.4f}, accuracy {val_accuracy}')

	fd_losslog.flush()
	fd_losslog.close()
	fd_metrics.close()

	probe = torch.zeros(batch_size, ntok, input_dim, device=device, dtype=dtype)
	def steps_to(threshold):
		for step, acc in eval_rows:
			if acc >= threshold:
				return step
		return None
	summary = {
		"attn_impl": attn_impl,
		"tag": nam,
		"task": task,
		"replicate": replicate,
		"seed": seed,
		"hidden_dim": hidden_dim,
		"n_heads": num_heads,
		"n_layers": n_layers,
		"n_recurse": n_recurse,
		"batch_size": batch_size,
		"epochs": num_epochs,
		"ntok": ntok,
		"amp": not no_amp,
		"total_params": total_params,
		"attn_params": attn_params,
		"fwd_flops_per_batch": model.calcFlops(probe),
		"attn_flops_per_batch": model.calcAttnFlops(probe),
		"train_seconds": train_seconds,
		"final_val_loss": avg_loss,
		"final_val_acc": val_accuracy,
		"embed": embed,
		**{f"final_{k}_acc": a for k, a in zip(test_sets, test_accs())},
		"steps_to_90": steps_to(90.0),
		"steps_to_95": steps_to(95.0),
		"steps_to_99": steps_to(99.0),
		"tokens_to_90": None if steps_to(90.0) is None else steps_to(90.0) * batch_size * ntok,
		"tokens_to_95": None if steps_to(95.0) is None else steps_to(95.0) * batch_size * ntok,
		"tokens_to_99": None if steps_to(99.0) is None else steps_to(99.0) * batch_size * ntok,
	}
	summary_path = LOSSLOG_DIR / f'summary_{nam}_t{task}_{log_name}_r{replicate}.json'
	summary_path.write_text(json.dumps(summary, indent=2))
	print(f"wrote {summary_path}")
	return model

if __name__ == '__main__':
	parser = argparse.ArgumentParser(description='Train aritmetic model')
	parser.add_argument('--device', type=str, default='auto',
						help='Device to use (cpu, cuda, auto)')
	parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
	parser.add_argument('--batch-size', type=int, default=32, help='Batch size for training')
	parser.add_argument('--hidden', type=int, default=256, help='Hidden dimension size')
	parser.add_argument('--heads', type=int, default=8, help='Number of attention heads')
	parser.add_argument('--attn', type=str, default='hypergraph',
						choices=[
							'hypergraph', 'hypergraph_1g', 'hypergraph_scatter', 'hypergraph_cuda', 'hypergraph_cuda_scatter', 'graph',
							'tree',
							'strassen',
							'tensor',
							'tensor_ens3',
							'standard',
						],
						help='Attention implementation to use')
	parser.add_argument('--log-name', type=str,
						help='postfix logname')
	parser.add_argument('--save', action='store_true',
        help='Load and save model parameters.')
	parser.add_argument('--task', type=int, help="what task to run the model on", required=True)
	parser.add_argument('--repl', type=int, default=1, help="what replicate this is",)
	parser.add_argument('--no-amp', action='store_true', help='Disable Torch automatic mixed precision')
	parser.add_argument('--layers', type=int, default=None, help='Override the 3-way/2-way layer-count rule')
	parser.add_argument('--tag', type=str, default='', help='Override the losslog impl tag')
	parser.add_argument('--eval-every', type=int, default=0, help='Validate every N steps (0 = only at the end)')
	parser.add_argument('--eval-batches', type=int, default=64, help='Validation batches per periodic eval')
	parser.add_argument('--embed', type=str, default='theoretical', choices=['theoretical', 'scaled', 'raw'],
						help='Task 8 input: paper features (/M^2), the same features /M, or a learned token table')
	args = parser.parse_args()
	
	model = trainModel(
		num_epochs=args.epochs,
		device=args.device,
		hidden_dim=args.hidden,
		num_heads=args.heads,
		attn_impl=args.attn,
		batch_size=args.batch_size,
		log_name=args.log_name,
		save_model=args.save,
		task = args.task,
		replicate = args.repl,
		no_amp = args.no_amp,
		n_layers_override = args.layers,
		tag = args.tag,
		eval_every = args.eval_every,
		eval_batches = args.eval_batches,
		embed = args.embed,
	)

