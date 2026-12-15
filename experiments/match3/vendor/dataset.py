# Vendored verbatim from the Strassen Attention reference implementation
# (furrutiav/strassen-attention-neurips25, commit 431ddc8, Apache-2.0),
# path data/match3/dataset.py. Do not edit: the parity claim depends on this
# being the paper's generator, byte for byte. Fixes and speedups belong in
# ../gen_data.py, which is checked against this file.
import torch
from torch.utils.data import Dataset
import random
import itertools
import numpy as np


class Match3Dataset(Dataset):
    def __init__(
        self, num_instances, seq_len, M=5, bins=1, min_len=3,num_bins=5,
    ):
        self.data = []
        self.labels = []
        self.M = M
        self.bins = bins
        self.seq_len = seq_len
        self.num_bins = num_bins

        possible_values = np.arange( 1, self.M)

        # Dynamically generate bins based on num_bins parameter
        self.containers = {f"{i * (100 // num_bins)}-{(i + 1) * (100 // num_bins)}%": [] for i in range(num_bins)}

        # Target number of sequences per subset (divide by num_bins)
        target_per_subset = num_instances // num_bins
        remainder = num_instances % num_bins

        # Create a map to adjust target sequence count per bin
        target_per_subset_map = {key: target_per_subset for key in self.containers}
        # Distribute the remainder across the bins
        for i, key in enumerate(self.containers):
            if i < remainder:
                target_per_subset_map[key] += 1

        total_ones, total_numbers = 0, 0
        
        rnd_instances = 5000

        if num_instances < rnd_instances:
            iter = num_instances
        else:
            iter = rnd_instances

        MAX_PERC_ONES = 40

        for i in range(iter):
            seq_len_obj = random.choice(range(min_len, seq_len + 1))
            perc_ones = random.choice(range(1,MAX_PERC_ONES)) 
            num_ones = int(seq_len_obj*perc_ones/100)

            seq = self.generate_sequence(seq_len_obj,
                                            values=possible_values,
                                            num_ones=num_ones)  # Generate sequence
            targets, sum_ones = self.get_targets(seq) 

            percent_ones = int(100*sum_ones/seq_len_obj)

            # Determine the bin for the sequence based on percent_ones
            bin_index = int(percent_ones // (100 / num_bins))
            
            if bin_index == num_bins:  # Ensure we don't exceed the last bin
                bin_index -= 1
            container_key = f"{bin_index * (100 // num_bins)}-{(bin_index + 1) * (100 // num_bins)}%"
            
            if len(self.containers[container_key]) < target_per_subset_map[container_key]:
                self.containers[container_key].append((seq, targets))
                total_ones += sum_ones
                total_numbers += seq_len_obj

        for key, container in self.containers.items():
            # Check if the bin still needs more sequences
            while len(container) < target_per_subset_map[key]:
                # Sample sequences and their labels from the existing bin
                sampled_seq, sampled_targets = random.choice(container)

                # Generate a permutation index
                permutation_index = np.random.permutation(len(sampled_seq))

                # Permute both the sequence and the labels using the same index
                permuted_seq = sampled_seq[permutation_index]
                permuted_targets = sampled_targets[permutation_index]

                # Update totals for ones and total numbers
                total_ones += np.sum(permuted_targets)
                total_numbers += len(permuted_seq)

                # Add the permuted sequence and targets to the bin
                self.containers[key].append((permuted_seq, permuted_targets))

            # Check if all containers have enough samples
            if all(len(self.containers[key]) >= target_per_subset_map[key] for key in self.containers):
                break
        
        # Now balance the dataset by sampling equally from each container
        self.save_data()

    def save_data(self):
        balanced_data = []
        balanced_labels = []

        for _, sequences in self.containers.items():
            
            for seq, target in sequences:
                balanced_data.append(seq)
                balanced_labels.append(target)

        self.data = balanced_data
        self.labels = balanced_labels

    def update_candidates(self,seq,values):
        size = len(seq)
        tup = list(itertools.combinations(seq, 2)) + [(seq[i],seq[i]) for i in range(size)]
        sum_jk = np.unique([np.sum(k) for k in tup ])

        label1_cand = [k for k in values for xjxk in sum_jk if (k + xjxk)%self.M == 0]
        label1_cand = np.unique(label1_cand + [k for k in values if 3*k % self.M == 0 ])
        label0_cand = np.setdiff1d( values,label1_cand )       

        return label1_cand,label0_cand
        

    def generate_sequence(self, size, values, num_ones):
        seq = np.array([])
        idx_ones = random.choices(range(2, size), k = num_ones)
        labels = []

        label1_cand = []
        label0_cand = np.array(values)
        ones_cnt = 0
        
        for i in range(size):
            if i > 0:
                if i in idx_ones and len(label1_cand) > 0:
                    seq = np.concatenate( ( seq,np.array([ random.choice( label1_cand )  ]) ) )
                    labels.append(1)
                elif len(label0_cand) > 0:
                    seq = np.concatenate( ( seq,np.array([ random.choice(label0_cand) ]) ) )
                    labels.append(0)
                else:
                    seq = np.concatenate( ( seq,np.array([ random.choice(label1_cand) ]) ) )
                
                label1_cand,label0_cand = self.update_candidates(seq,values)

            else:
                seq = np.concatenate( (seq,[random.choice(values)]) )
                label1_cand,label0_cand = self.update_candidates(seq,values)
                labels.append(0)
            
            _, ones_cnt = self.get_targets(seq=seq)
            if ones_cnt >= num_ones:
                while len(seq) < size:
                    if len(label0_cand) > 0:
                        seq = np.concatenate( ( seq,np.array([ random.choice(label0_cand) ]) ) )
                        label1_cand,label0_cand = self.update_candidates(seq,values)
                    else:
                        seq = np.concatenate( ( seq,np.array([ random.choice(label1_cand) ]) ) )
                break
                
        permutation_index = np.random.permutation(size)
        seq = seq[permutation_index]
        return seq

    def get_targets(self, seq):
        targets = np.zeros_like(seq)

        for i in range(len(seq)):
            for j in range(len(seq)):
                for k in range(len(seq)):
                    if (seq[i] + seq[j] + seq[k]) % self.M == 0:
                        targets[i] = 1
                        break
        return targets, np.sum(targets)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        labels = self.labels[idx]
        seq = self.data[idx]
        shape = seq.shape[0]

        return {
            "seq_input": torch.tensor(seq, dtype=torch.int),
            "shape": shape,
            "labels": torch.tensor(labels, dtype=torch.int),
        }
