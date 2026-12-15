import itertools
from functools import lru_cache
import random
import numpy as np
import matplotlib.pyplot as plt
import pdb

# OPS = ['+', '-', '*', '/']
# OPS = ['+', '-', '*']
OPS = ['+']
COMMUTATIVE_OPS = {'+', '*'}

@lru_cache(maxsize=None)
def count_c(node):
	"""Tersely count constant nodes in the AST structure."""
	if isinstance(node, str): return int(node == 'C')
	return count_c(node[1]) + count_c(node[2])

@lru_cache(maxsize=None)
def generate_ast(d, V, C):
	"""Generates optimal DAG of abstract syntax trees."""
	if d == 0:
		return [f"x_{i+1}" for i in range(V)] + (["C"]*C if C > 0 else [])

	trees = []
	for op in OPS:
		is_comm = op in COMMUTATIVE_OPS
		for dl, dr in itertools.product(range(d), repeat=2):
			if max(dl, dr) != d - 1 or (is_comm and dl > dr): continue

			lefts, rights = generate_ast(dl, V, C), generate_ast(dr, V, C)
			pairs = itertools.combinations_with_replacement(lefts, 2) if (is_comm and dl == dr) \
				else itertools.product(lefts, rights)

			for L, R in pairs:
				# if L == 'C' and R == 'C': continue # Fold constants
				if op in ('-', '/') and L == R: continue # Fold identities
				if count_c(L) + count_c(R) <= C:   # <-- Efficiently prune bounded constants!
					trees.append((op, L, R))

	return trees

def compile_ast(ast):
	"""
	Traverses the AST once. Returns:
	1. The readable string expression.
	2. The number of constants required.
	3. The number of variables used.
	4. A fast compiled lambda function: func(X, C, P)
	"""
	c_idx = 0
	used_vars = set() # Track unique variables

	def build(node, is_root=True):
		nonlocal c_idx
		if isinstance(node, str):
			if node.startswith('x_'):
				used_vars.add(node) # Log variable usage!
				return node, f"X[{int(node[2:]) - 1}]"
			idx, c_idx = c_idx, c_idx + 1
			return f"const_{idx+1}", f"C[{idx}]"

		op, L, R = node
		l_str, l_code = build(L, False)
		r_str, r_code = build(R, False)

		expr_str = f"{l_str} {r_str} {op}" if is_root else f"({l_str} {r_str} {op})" # use reverse polish notation

		if op == '+': code = f"({l_code} + {r_code}) % P"
		if op == '-': code = f"({l_code} - {r_code}) % P"
		if op == '*': code = f"({l_code} * {r_code}) % P"
		if op == '/': code = f"({l_code} * pow({r_code}, -1, P)) % P"

		return expr_str, code

	expr_str, code_str = build(ast)
	func = eval(f"lambda X, C, P: {code_str}")

	return expr_str+' =', c_idx, len(used_vars), func

def evaluate_autoregressive(func, init_X, C_vals, L=1, P=113):
	"""
	Evaluates the compiled function autoregressively.
	init_X: e.g., [1, 2] -> x_2(t-2)=1, x_1(t-1)=2.
	"""
	# X represents the sliding window: [x_1, x_2, ...] -> [2, 1]
	X = list(reversed(init_X))
	seq = list(init_X)

	for _ in range(L):
		try:
			next_val = func(X, C_vals, P)
		except ValueError:
			return None # pow(0, -1, P) throws ValueError (Division by Zero)

		seq.append(next_val)
		# Shift the autoregressive window efficiently
		X = [next_val] + X[:-1]

	return seq

def gen_data(mode, max_d, V, C, P=113, L=1, data_size=1000, exact_v=True, min_v=0, max_formulas=0, n_distract=0, formula_frac=0.6):
	"""
	mode 'grok': Formulas shared. Inputs (init_conditions & constants) split 60/40. (Grokking)
	mode 'formulas': Formulas split 60/40. Inputs sampled uniformly. (Formula generalization)
	mode 'both': Formulas split by formula_frac; inputs of the train formulas split 60/40.
		Returns a third list holding the held-out formulas.
	min_v : minimum distinct variables per formula; an int, or a dict keyed by depth
	n_distract : extra input values (x_{V+1}..) that no formula references
	max_d : maximum formula depth
	V :  upper limit of variables
	C :  upper limit of constants
	L : length of autoregressive roll-out
	"""
	# 1. Compile all valid formulas from ASTs
	formulas, depths = [], []
	for d in range(max_d + 1):
		for ast in generate_ast(d, V, C):
			expr_str, num_c, num_v, func = compile_ast(ast)
			if exact_v and num_v != V:
				continue
			mv = min_v.get(d, 0) if isinstance(min_v, dict) else min_v
			if mv and num_v < mv:
				continue
			formulas.append((expr_str, num_c, func))
			depths.append(d)

	if max_formulas:
		formulas = formulas[:max_formulas]
		depths = depths[:max_formulas]

	# 2. Assign formulas to Train/Test (Mode B only)
	if mode != 'grok':
		# stratified by depth, so every split trains on formulas of each depth
		train_formulas = set()
		for d in set(depths):
			names = [f[0] for f, fd in zip(formulas, depths) if fd == d]
			random.shuffle(names)
			train_formulas.update(names[:round(len(names) * formula_frac)])

	train_data, test_data, test_formula_data = [], [], []
	seen = set()
	patience = 0

	while len(train_data) + len(test_data) < data_size and patience < 5000:
		# Sample uniformly
		expr_str, num_c, func = random.choice(formulas)
		inputs = tuple(random.randrange(P) for _ in range(V + n_distract + num_c))

		# Deduplication
		key = (expr_str, inputs)
		if key in seen:
			patience += 1
			continue

		seen.add(key)
		patience = 0

		# Evaluate
		init_X, C_vals = inputs[:V + n_distract], inputs[V + n_distract:]
		seq = evaluate_autoregressive(func, init_X, C_vals, L, P)

		if seq is None:
			continue # discard formulas that hit Division by Zero

		# Replace constants in the string safely (reverse order avoids const_10 -> const_1 bug)
		final_str = expr_str
		for i in reversed(range(num_c)):
			final_str = final_str.replace(f"const_{i+1}", str(C_vals[i]))

		record = (final_str, init_X, seq)

		# 3. Route to Train or Test based on the Mode rules
		if mode == 'both' and expr_str not in train_formulas:
			test_formula_data.append(record)
			continue
		if mode == 'formulas':
			# Check which formula split this belongs to
			is_train = expr_str in train_formulas
		else:
			# Hash the inputs to get a stable 60/40 split across all formulas
			is_train = hash(inputs) % 100 < 60

		if is_train:
			train_data.append(record)
		else:
			test_data.append(record)

	if mode == 'both':
		return train_data, test_data, test_formula_data
	return train_data, test_data

OP_MAP = {'+': 0, '-': 1, '*': 2, '/': 3, '(': 4, ')': 5,'=':6,'_':7,'|':8}

def to_numpy(*datasets, P=113, L=1, n_pad=2, shuffle_layout=False):
	"""Maps expressions and sequences to an int32 numpy array, padding the expression.
	shuffle_layout: expression and value blocks in random order, joined by '|', at a random
	offset within the row (remaining slots hold '_'), so no field sits at a fixed position."""

	def tokenize(expr):
		# Safely separate parens so .split() works cleanly
		for r in '()': expr = expr.replace(r, f' {r} ')
		return [
			P + OP_MAP[t] if t in OP_MAP
			else P + len(OP_MAP) + int(t[2:]) if t.startswith('x_')
			else int(t)
			for t in expr.split()
		]
	# Pre-parse to compute the max expression length
	parsed = [[(tokenize(e), ic, seq[-L:]) for e, ic, seq in data] for data in datasets]
	# initial conditions are absorbed into seq

	max_e = max((len(e) for pd in parsed for e,_,_ in pd), default=0)
	ic_l = len(parsed[0][0][1])
	seq_l = len(parsed[0][0][2])# train and test must be the same len
	total_len = max_e + ic_l + seq_l + n_pad + int(shuffle_layout)
	pad = P + OP_MAP['_']

	def build_array(parsed_data):
		# Pre-allocate contiguous array filled with -1
		arr = np.full((len(parsed_data), total_len), -1, dtype=np.int32)
		for i, (e_toks, ic, seq) in enumerate(parsed_data):
			if shuffle_layout:
				blocks = [e_toks, [P + OP_MAP['|']], list(ic)]
				if random.random() < 0.5:
					blocks.reverse()
				body = sum(blocks, [])
				off = random.randint(0, total_len - seq_l - len(body))
				arr[i, :-seq_l] = pad
				arr[i, off:off+len(body)] = body
			else:
				arr[i, :len(e_toks)] = e_toks  # Drop expression at the start
				arr[i, max_e:max_e+ic_l] = ic
				arr[i, max_e+ic_l:max_e+ic_l+n_pad] = pad
			arr[i,-seq_l:] = seq
		return arr
	# return the maximum expression length & np arrays, one per dataset.
	return (max_e, *[build_array(pd) for pd in parsed])

def from_numpy(data, P):
	# inefficiently convert from a numpy array to string
	o = ""
	for r in range(data.shape[0]):
		for c in range(data.shape[1]):
			v = data[r,c]
			if v < P:
				o += str(v) + " "
			elif v < P + len(OP_MAP):
				o += list(OP_MAP)[v-P] + " "
			else:
				o += f"x_{v - P - len(OP_MAP)} "
		o += "\n"
	return o

if __name__ == "__main__":
	V = 2 # Variables
	C = 1 # Constant
	D = 2 # Depth

	init_conditions = [1, 2] # x_2(t-2) = 1, x_1(t-1) = 2
	c_vals = [3, 5, 7]       # Plentiful constants for 'C' mapping

	count = 0
	for d in range(D + 1):
		for ast in generate_ast(d, V, C):
			expr_str, num_c, num_vars, func = compile_ast(ast)

			# Slice only the constants this specific formula requires
			formula_constants = c_vals[:num_c]

			# Run the autoregression!
			seq = evaluate_autoregressive(func, init_conditions, formula_constants, L=5)

			# Only print formulas that survived (didn't divide by zero)
			if seq is not None:
				print(f"{expr_str:<30} | Consts: {formula_constants} | Seq: {seq}")
				count += 1

			if count >= 10: break
		if count >= 10: break

	print("Generating max_d=2 V=4, C=3, L=1")
	train_A, test_A = gen_data('grok', max_d=2, V=4, C=3, L=1, data_size=50, exact_v=False)
	for row in train_A: print(f"Train: {row}")
	for row in test_A:  print(f"Test:  {row}")

	# check numpy conversion
	max_exprlen, train_np, test_np = to_numpy(train_A, test_A, P=113)
	fig,axs = plt.subplots(2, 1, figsize=(12, 6))
	axs[0].imshow(train_np.T - 113)
	axs[0].set_title('Train')
	axs[1].imshow(test_np.T - 113)
	axs[1].set_title('Test')
	plt.show()
	print(from_numpy(train_np[0:5,:], 113))

