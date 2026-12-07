import os
import torch
from torch.utils.data import Dataset

from Bio.Seq import Seq
from pyfaidx import Fasta
import pybedtools

from utils.utils import one_hot_encode

class SequenceDataset(Dataset):
    def __init__(self, bed_file_path=None, genome_fasta_path=None, manual_sequences=None):
        """
        Initialize dataset with BED file and/or manual sequences for inference
        
        Args:
            bed_file_path: Path to BED file with genomic regions
            genome_fasta_path: Path to genome FASTA file
            manual_sequences: Dict of {seq_id: sequence_string}
        """
        self.sequences = []
        self.seq_ids = []
        self.metadata = []
        
        # Load sequences from BED file
        if bed_file_path and genome_fasta_path:
            self._load_from_bed(bed_file_path, genome_fasta_path)
        
        # Add manual sequences
        if manual_sequences:
            self._add_manual_sequences(manual_sequences)
        
        print(f"Loaded {len(self.sequences)} sequences")
    
    def _load_from_bed(self, bed_file_path, genome_fasta_path):
        """Load sequences from BED file"""
        if not os.path.exists(bed_file_path):
            raise FileNotFoundError(f"BED file not found: {bed_file_path}")
        
        bed_entries = list(pybedtools.BedTool(bed_file_path))
        fasta = Fasta(genome_fasta_path)
        
        print(f"Loading {len(bed_entries)} sequences from BED file...")
        
        for i, bed_entry in enumerate(bed_entries):
            chrom = bed_entry.chrom
            start = bed_entry.start
            end = bed_entry.end
            
            # Extract sequence
            seq = str(fasta[chrom][start:end]).upper()
            
            # Create sequence ID
            seq_id = f"{chrom}:{start}-{end}"
            
            # Parse labels from BED name field
            if hasattr(bed_entry, 'name') and bed_entry.name:
                labels = bed_entry.name.split(',')
            else:
                labels = []
            
            # Create simplified metadata
            metadata = {
                'chrom': chrom,
                'start': start,
                'end': end,
                'labels': labels,
                'index': i,
                'source': 'bed_file'
            }
            
            self.sequences.append(seq)
            self.seq_ids.append(seq_id)
            self.metadata.append(metadata)
            
            # if (i + 1) % 1000 == 0:
            print(f"  Loaded {len(bed_entries)} sequences from BED")
        
        fasta.close()
    
    def _add_manual_sequences(self, manual_sequences):
        """Add manual sequences to the dataset"""
        
        print(f"Adding {len(manual_sequences)} manual sequences...")
        
        for seq_id, sequence in manual_sequences.items():
            metadata = {
                'chrom': 'manual',
                'start': 0,
                'end': len(sequence),
                'labels': [],  # No known labels for manual sequences
                'index': len(self.sequences),  # Use current index
                'source': 'manual'
            }
            
            self.sequences.append(sequence.upper())
            self.seq_ids.append(seq_id)
            self.metadata.append(metadata)
    
    def __len__(self):
        """Return total number of sequences"""
        return len(self.sequences)
    
    def __getitem__(self, idx):
        """Get a sequence sample"""
        sequence = self.sequences[idx]
        seq_id = self.seq_ids[idx]
        metadata = self.metadata[idx].copy()
        
        # Convert sequence to one-hot encoding for processing
        encoded_seq = one_hot_encode(Seq(sequence))
        
        # Fix the tensor warning by checking if it's already a tensor
        if torch.is_tensor(encoded_seq):
            encoded_seq_tensor = encoded_seq.detach().clone()
        else:
            encoded_seq_tensor = torch.tensor(encoded_seq, dtype=torch.float32)
        
        return {
            'sequence': sequence,
            'seq_id': seq_id,
            'metadata': metadata,
            'encoded_seq': encoded_seq_tensor
        }