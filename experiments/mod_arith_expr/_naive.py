import torch
import torch.nn as nn
import math
import pdb
import numpy as np

class QuickGELU(nn.Module):
	def forward(self, x: torch.Tensor):
		return x * torch.sigmoid(1.702 * x)

class _HypergraphAttentionNaive(nn.Module):
	"""Pure-PyTorch naive O(N^3) implementation for correctness testing."""
	def __init__(
			self, d_model, n_heads, dropout_rate=0,
			head_subspaces=False,
			scatter=False,
			yq_only=False,
			qrs_bias=False,
			value_bias=False,
			out_bias=False,
			headnorm=False,
			**kwargs):
		super().__init__()

		self.d_model = d_model
		self.n_heads = n_heads
		if head_subspaces:
			self.d_head = d_model//n_heads
		else:
			self.d_head = d_model
		self.head_subspaces = head_subspaces
		self.d_val = self.d_head*1
		self.scatter = scatter
		self.yq_only = yq_only  # 2-simplicial: gather to Q only, no R/S gathers
		self.headnorm = headnorm
		if headnorm:
			self.Q_norm = nn.RMSNorm(self.d_head)
			self.R_norm = nn.RMSNorm(self.d_head)
			self.S_norm = nn.RMSNorm(self.d_head)

		self.Wq = nn.Linear(d_model, self.d_head*n_heads, bias=qrs_bias, **kwargs)
		self.Wr = nn.Linear(d_model, self.d_head*n_heads, bias=qrs_bias, **kwargs)
		self.Ws = nn.Linear(d_model, self.d_head*n_heads, bias=qrs_bias, **kwargs)

		value_proj_multiplier = 2 if self.scatter else 1
		self.Wv_q = nn.Linear(d_model, self.d_val*n_heads*value_proj_multiplier, bias=value_bias, **kwargs)
		self.Wv_r = nn.Linear(d_model, self.d_val*n_heads*value_proj_multiplier, bias=value_bias, **kwargs)
		self.Wv_s = nn.Linear(d_model, self.d_val*n_heads*value_proj_multiplier, bias=value_bias, **kwargs)

		self.Wo = nn.Linear(self.d_model*3, d_model, bias=out_bias, **kwargs)
		nn.init.normal_(self.Wo.weight, std=1.0 / np.sqrt(d_model))

		self.dropout = nn.Dropout(dropout_rate)
		self.gelu = QuickGELU()

	def forward(self, x, rotary_emb, mask=None, a_noise=None):
		# noise is assumed to be Gumbel distributed
		# is broadcast added to the attention before the softmax.
		out_dtype = x.dtype
		x = x.float()
		batch_size, ntok, d_model = x.shape

		if rotary_emb is not None:
			Q = rotary_emb.rotate_queries_or_keys(self.Wq(x))
			R = rotary_emb.rotate_queries_or_keys(self.Wr(x))
			S = rotary_emb.rotate_queries_or_keys(self.Ws(x))
		else:
			Q = self.Wq(x)
			R = self.Wr(x)
			S = self.Ws(x)

		Q = Q.reshape(batch_size, ntok, self.n_heads, self.d_head).permute(0, 2, 1, 3)
		R = R.reshape(batch_size, ntok, self.n_heads, self.d_head).permute(0, 2, 1, 3)
		S = S.reshape(batch_size, ntok, self.n_heads, self.d_head).permute(0, 2, 1, 3)
		if self.headnorm:
			Q = self.Q_norm(Q)
			R = self.R_norm(R)
			S = self.S_norm(S)

		if self.scatter:
			# split the values into scatter and gather components
			Vq_full = self.Wv_q(x)
			Vr_full = self.Wv_r(x)
			Vs_full = self.Wv_s(x)
			Vq, Vq_ = Vq_full.reshape(batch_size, ntok, self.n_heads, self.d_val*2).permute(0, 2, 1, 3).split(self.d_val, dim=-1)
			Vr, Vr_ = Vr_full.reshape(batch_size, ntok, self.n_heads, self.d_val*2).permute(0, 2, 1, 3).split(self.d_val, dim=-1)
			Vs, Vs_ = Vs_full.reshape(batch_size, ntok, self.n_heads, self.d_val*2).permute(0, 2, 1, 3).split(self.d_val, dim=-1)
		else:
			Vq = self.Wv_q(x).reshape(batch_size, ntok, self.n_heads, self.d_val).permute(0, 2, 1, 3)
			Vr = self.Wv_r(x).reshape(batch_size, ntok, self.n_heads, self.d_val).permute(0, 2, 1, 3)
			Vs = self.Wv_s(x).reshape(batch_size, ntok, self.n_heads, self.d_val).permute(0, 2, 1, 3)

		A = torch.einsum('bhid,bhjd,bhkd->bhijk', Q, R, S)
		if not self.headnorm:
			A = A / (math.sqrt(self.d_head)) # not needed with QRS norm / scaling
		if a_noise is not None:
			A_ = A + a_noise # run multiple passes to get samples; can vectorize later
		else:
			A_ = A

		dot_product_q = A_.flatten(3, 4) # BHI(JK)
		dot_product_r = A_.permute(0, 1, 3, 2, 4).flatten(3, 4) # BHJ(IK)
		dot_product_s = A_.permute(0, 1, 4, 2, 3).flatten(3, 4) # BHK(IJ)

		if mask is not None:
			if mask.ndim == 2:
				# mask is the standard 2D matrix (ntok, ntok)
				# add in a (dummy, broadcasted) batch dim
				mask = mask[None,:,:]
			# otherwise can have a different mask per batch element
			assert(mask.ndim == 3)
			valid = mask > 0 # convert to boolean (byte)
			# any i can attend to j,k <= i (likewise for the other 2 permutations).
			valid3 = (valid[:,:,:,None] & valid[:,:,None,:]).flatten(2, 3)
			invalid3 = ~(valid3[:,None,:,:])
			# the three dot_products are permuted and flattened so that the last dim is the softmax dim.
			dot_product_q = dot_product_q.masked_fill(invalid3, float('-inf'))
			dot_product_r = dot_product_r.masked_fill(invalid3, float('-inf'))
			dot_product_s = dot_product_s.masked_fill(invalid3, float('-inf'))

		Aq = torch.softmax(dot_product_q, dim=-1).reshape(A_.shape)
		Aq = torch.nan_to_num(Aq, nan=0.0)

		if self.yq_only:
			Y_q = torch.einsum('bhijk,bhjd,bhkd->bhid', Aq, Vr, Vs)
			y = self.gelu(Y_q)
			if self.head_subspaces:
				y = y.permute(0, 2, 1, 3).reshape(batch_size, ntok, self.d_model)
			else:
				y = y.permute(0, 2, 1, 3).sum(dim=2).squeeze()
			return y.to(out_dtype), A

		Ar = torch.softmax(dot_product_r, dim=-1).reshape(A_.shape)
		Ar = Ar.permute(0, 1, 3, 2, 4)
		Ar = torch.nan_to_num(Ar, nan=0.0)

		As = torch.softmax(dot_product_s, dim=-1).reshape(A_.shape)
		As = As.permute(0, 1, 3, 4, 2)
		As = torch.nan_to_num(As, nan=0.0)

		Y_q = torch.einsum('bhijk,bhjd,bhkd->bhid', Aq, Vr, Vs)
		Y_r = torch.einsum('bhijk,bhid,bhkd->bhjd', Ar, Vq, Vs)
		Y_s = torch.einsum('bhijk,bhid,bhjd->bhkd', As, Vq, Vr)
		Y_q = self.gelu(Y_q)
		Y_r = self.gelu(Y_r)
		Y_s = self.gelu(Y_s)
		# y = torch.cat((Y_q, Y_r, Y_s), dim=-1)
		y = Y_q + Y_r + Y_s
		# NOTE: cat -> projection, GeLU, and no GELU all more-or-less work well.

		if self.scatter:
			# NOTE: option for diamond op in scatter being 'add' removed.
			# (see README.md)
			Y_q_ = torch.einsum('bhijk,bhjd,bhijk,bhkd->bhid', Ar, Vr_, As, Vs_)
			Y_r_ = torch.einsum('bhijk,bhid,bhijk,bhkd->bhjd', Aq, Vq_, As, Vs_)
			Y_s_ = torch.einsum('bhijk,bhid,bhijk,bhjd->bhkd', Aq, Vq_, Ar, Vr_)
			Y_q_ = self.gelu(Y_q_)
			Y_r_ = self.gelu(Y_r_)
			Y_s_ = self.gelu(Y_s_)
			# y = y + torch.cat((Y_q_, Y_r_, Y_s_), dim=-1)
			y = Y_q_ + Y_r_ + Y_s_

		# y = self.Wo(y) # required w/ torch.cat
		if self.head_subspaces:
			y = y.permute(0, 2, 1, 3).reshape(batch_size, ntok, self.d_model)
		else:
			y = y.permute(0, 2, 1, 3).sum(dim=2).squeeze()

		return y.to(out_dtype), A

	def calcFlops(self, x):
		bs, ntok, d_model = x.shape
		f = 0.0
		f += 3 * bs * ntok * d_model**2 * self.n_heads*d_model
		f += 3 * bs * ntok * d_model**2 * self.n_heads*d_model*2
		f += bs * self.n_heads * ntok**3 * d_model * 2
		f += bs * self.n_heads * ntok**3 * 2 * 3
		f += bs * self.n_heads * ntok**3 * d_model * 3
		f += bs * self.n_heads * ntok**3 * d_model * 3 * 3
		f += bs * self.n_heads * ntok * d_model * (6 + 6)
		f += bs * self.n_heads * ntok * d_model**2
		return f

class _GraphAttentionNaive(nn.Module):
	"""Pure-PyTorch naive standard 2-way attention for comparison testing."""
	def __init__(self, d_model, n_heads, dropout_rate=0, head_subspaces=False, **kwargs):
		super().__init__()

		self.d_model = d_model
		self.n_heads = n_heads
		if head_subspaces:
			self.d_head = d_model//n_heads
		else:
			self.d_head = d_model
		self.head_subspaces = head_subspaces

		self.Wq = nn.Linear(d_model, self.d_head*n_heads, bias=True, **kwargs)
		self.Wk = nn.Linear(d_model, self.d_head*n_heads, bias=True, **kwargs)
		self.Wv = nn.Linear(d_model, self.d_head*n_heads, bias=True, **kwargs)
		self.Wo = nn.Linear(d_model, d_model, bias=True, **kwargs)
		nn.init.normal_(self.Wo.weight, std=1.0 / np.sqrt(d_model))
		self.gelu = QuickGELU()

	def forward(self, x, rotary_emb, mask=None, a_noise=None):
		"""
		mask: bool[batch, query, target] if provided
		"""
		out_dtype = x.dtype
		x = x.float()
		batch_size, ntok, d_model = x.shape

		if rotary_emb is not None:
			Q = rotary_emb.rotate_queries_or_keys(self.Wq(x))
			K = rotary_emb.rotate_queries_or_keys(self.Wk(x))
		else:
			Q = self.Wq(x)
			K = self.Wk(x)
		V = self.Wv(x)

		Q = Q.reshape(batch_size, ntok, self.n_heads, self.d_head).permute(0, 2, 1, 3)
		K = K.reshape(batch_size, ntok, self.n_heads, self.d_head).permute(0, 2, 1, 3)

		V = V.reshape(batch_size, ntok, self.n_heads, self.d_head).permute(0, 2, 1, 3)

		A = torch.einsum('bhid,bhjd->bhij', Q, K) / np.sqrt(self.d_head)
		if mask is not None:
			if mask.ndim == 2:
				mask = mask[None,:,:] # unsqueeze batch dim
			mask = mask[:,None,:,:] # unsqueeze head dimension
			invalid = mask <= 0
			A = A.masked_fill(invalid, -torch.inf)
		A = torch.softmax(A, dim=-1)
		A = torch.nan_to_num(A, nan=0.0) # needed if all positions of mask are False
		y = torch.einsum('bhij,bhjd->bhid', A, V)

		if self.head_subspaces:
			y = y.permute(0,2,1,3)
			y = y.reshape(batch_size, ntok, d_model)
		else:
			y = y.permute(0, 2, 3, 1).sum(dim=3).squeeze()
		# y = self.gelu(y)
		# y = self.Wo(y)
		return y.to(out_dtype), None

	def calcFlops(self, x):
		bs, ntok, d_model = x.shape
		f = 0.0
		f += 3 * bs * ntok * d_model**2 * self.n_heads*d_model
		f += bs * self.n_heads * ntok**2 * d_model
		f += bs * self.n_heads * ntok**2 * 2
		f += bs * self.n_heads * ntok * d_model**2 * 2
		f += bs * self.n_heads * ntok * d_model * (2 + 6)
		f += bs * ntok * d_model**2
		return f

class _HypergraphAttentionTC(_HypergraphAttentionNaive):
	"""Same parameters as _HypergraphAttentionNaive, CUDA tensor-core attention core."""
	def forward(self, x, rotary_emb, mask=None, a_noise=None):
		from att3ntion._autograd import _HypergraphAttentionAutograd
		if a_noise is not None:
			raise ValueError("_HypergraphAttentionTC does not support attention noise")
		if self.scatter or self.headnorm:
			raise ValueError("_HypergraphAttentionTC supports the gather path without headnorm")
		out_dtype = x.dtype
		x = x.float()
		batch_size, ntok, d_model = x.shape

		if rotary_emb is not None:
			Q = rotary_emb.rotate_queries_or_keys(self.Wq(x))
			R = rotary_emb.rotate_queries_or_keys(self.Wr(x))
			S = rotary_emb.rotate_queries_or_keys(self.Ws(x))
		else:
			Q = self.Wq(x)
			R = self.Wr(x)
			S = self.Ws(x)

		Q = Q.reshape(batch_size, ntok, self.n_heads, self.d_head).permute(0, 2, 1, 3)
		R = R.reshape(batch_size, ntok, self.n_heads, self.d_head).permute(0, 2, 1, 3)
		S = S.reshape(batch_size, ntok, self.n_heads, self.d_head).permute(0, 2, 1, 3)

		Vq = self.Wv_q(x).reshape(batch_size, ntok, self.n_heads, self.d_val).permute(0, 2, 1, 3)
		Vr = self.Wv_r(x).reshape(batch_size, ntok, self.n_heads, self.d_val).permute(0, 2, 1, 3)
		Vs = self.Wv_s(x).reshape(batch_size, ntok, self.n_heads, self.d_val).permute(0, 2, 1, 3)
		zero = torch.zeros_like(Vq)

		Y_q, Y_r, Y_s, _, _, _ = _HypergraphAttentionAutograd.apply(
			Q, R, S, Vq, zero, Vr, zero, Vs, zero, mask, 0.0, False)

		y = self.gelu(Y_q) + self.gelu(Y_r) + self.gelu(Y_s)
		y = y.permute(0, 2, 1, 3).reshape(batch_size, ntok, self.d_model)
		return y.to(out_dtype), None

class _PolyAttention(nn.Module):
	"""Single-gather (Y_q) attention with a tree, strassen or tensor logit (Strassen Attention,
	arXiv:2501.19215). n_ensemble > 1 runs independent copies, each with its own logits and
	values, summed through one output projection: Match3's tensor_ens3 control."""
	SUPPORTED_POLYNOMIALS = ("tree", "strassen", "tensor")

	def __init__(self, d_model, n_heads, head_subspaces=True, polynomial="tensor", n_ensemble=1, **kwargs):
		super().__init__()
		if polynomial not in self.SUPPORTED_POLYNOMIALS:
			raise ValueError(f"polynomial must be one of {self.SUPPORTED_POLYNOMIALS}, got {polynomial!r}")
		self.polynomial = polynomial
		self.d_model = d_model
		self.n_heads = n_heads
		self.d_head = d_model // n_heads if head_subspaces else d_model
		self.head_subspaces = head_subspaces
		self.n_ensemble = n_ensemble
		n_slots = n_heads * n_ensemble

		self.Wq = nn.Linear(d_model, self.d_head * n_slots, bias=False, **kwargs)
		self.Wr = nn.Linear(d_model, self.d_head * n_slots, bias=False, **kwargs)
		self.Ws = nn.Linear(d_model, self.d_head * n_slots, bias=False, **kwargs)
		self.Wv_r = nn.Linear(d_model, self.d_head * n_slots, bias=True, **kwargs)
		self.Wv_s = nn.Linear(d_model, self.d_head * n_slots, bias=True, **kwargs)
		self.Wo = nn.Linear(d_model, d_model, bias=True, **kwargs)
		self.gelu = QuickGELU()

	def _compute_logits(self, Q, R, S):
		if self.polynomial == "tree":
			Aqr = torch.einsum('bhid,bhjd->bhij', Q, R)
			Ars = torch.einsum('bhjd,bhkd->bhjk', R, S)
			logits = Aqr.unsqueeze(-1) + Ars.unsqueeze(2)
		elif self.polynomial == "strassen":
			Aqr = torch.einsum('bhid,bhjd->bhij', Q, R)
			Ars = torch.einsum('bhjd,bhkd->bhjk', R, S)
			Aqs = torch.einsum('bhid,bhkd->bhik', Q, S)
			logits = Aqr.unsqueeze(-1) + Ars.unsqueeze(2) + Aqs.unsqueeze(3)
		else:
			logits = torch.einsum('bhid,bhjd,bhkd->bhijk', Q, R, S)
		return logits / math.sqrt(self.d_head)

	def forward(self, x, rotary_emb, mask=None, a_noise=None):
		if a_noise is not None:
			raise ValueError("_PolyAttention does not support attention noise")
		out_dtype = x.dtype
		x = x.float()
		batch_size, ntok, d_model = x.shape

		if rotary_emb is not None:
			Q = rotary_emb.rotate_queries_or_keys(self.Wq(x))
			R = rotary_emb.rotate_queries_or_keys(self.Wr(x))
			S = rotary_emb.rotate_queries_or_keys(self.Ws(x))
		else:
			Q = self.Wq(x)
			R = self.Wr(x)
			S = self.Ws(x)

		n_slots = self.n_heads * self.n_ensemble
		Q = Q.reshape(batch_size, ntok, n_slots, self.d_head).permute(0, 2, 1, 3)
		R = R.reshape(batch_size, ntok, n_slots, self.d_head).permute(0, 2, 1, 3)
		S = S.reshape(batch_size, ntok, n_slots, self.d_head).permute(0, 2, 1, 3)
		Vr = self.Wv_r(x).reshape(batch_size, ntok, n_slots, self.d_head).permute(0, 2, 1, 3)
		Vs = self.Wv_s(x).reshape(batch_size, ntok, n_slots, self.d_head).permute(0, 2, 1, 3)

		logits = self._compute_logits(Q, R, S)
		flat_logits = logits.flatten(3, 4)
		if mask is not None:
			if mask.ndim == 2:
				mask = mask[None, :, :]
			valid = mask > 0
			valid3 = (valid[:, :, :, None] & valid[:, :, None, :]).flatten(2, 3)
			flat_logits = flat_logits.masked_fill(~valid3[:, None], float('-inf'))

		P = torch.softmax(flat_logits, dim=-1).reshape(logits.shape)
		P = torch.nan_to_num(P, nan=0.0)
		Y = self.gelu(torch.einsum('bhijk,bhjd,bhkd->bhid', P, Vr, Vs))

		if self.head_subspaces:
			y = Y.permute(0, 2, 1, 3).reshape(batch_size, ntok, self.n_ensemble, self.d_model).sum(dim=2)
		else:
			y = Y.permute(0, 2, 1, 3).sum(dim=2).squeeze()
		y = self.Wo(y)
		return y.to(out_dtype), None

	def calcFlops(self, x):
		bs, ntok, d_model = x.shape
		n_slots = self.n_heads * self.n_ensemble
		n3 = bs * n_slots * ntok**3
		f = 5 * 2 * bs * ntok * d_model * self.d_head * n_slots
		if self.polynomial == "tree":
			f += 2 * 2 * bs * n_slots * ntok**2 * self.d_head + n3 * 2
		elif self.polynomial == "strassen":
			f += 3 * 2 * bs * n_slots * ntok**2 * self.d_head + n3 * 3
		else:
			f += 3 * n3 * self.d_head
		f += 6 * n3 + 3 * n3 * self.d_head
		f += 2 * bs * ntok * d_model**2
		return f
