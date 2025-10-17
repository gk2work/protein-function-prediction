"""
Script to download required datasets for protein function prediction
Downloads UniProt, GO annotations, and GO ontology files
"""

import os
import urllib.request
import gzip
import shutil
from pathlib import Path
from tqdm import tqdm


class DownloadProgressBar(tqdm):
    """Progress bar for downloads"""
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_file(url: str, output_path: str, description: str = "Downloading"):
    """Download file with progress bar"""
    print(f"{description}: {url}")
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=description) as t:
        urllib.request.urlretrieve(url, filename=output_path, reporthook=t.update_to)
    
    print(f"Saved to: {output_path}")


def decompress_gz(gz_path: str, output_path: str):
    """Decompress .gz file"""
    print(f"Decompressing {gz_path}...")
    
    with gzip.open(gz_path, 'rb') as f_in:
        with open(output_path, 'wb') as f_out:
            shutil.copyfileobj(f_in, f_out)
    
    # Remove compressed file
    os.remove(gz_path)
    print(f"Decompressed to: {output_path}")


def download_uniprot_swissprot(output_dir: str = "data/raw/uniprot"):
    """Download UniProt/Swiss-Prot database"""
    url = "https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete/uniprot_sprot.fasta.gz"
    
    gz_path = os.path.join(output_dir, "uniprot_sprot.fasta.gz")
    fasta_path = os.path.join(output_dir, "uniprot_sprot.fasta")
    
    if os.path.exists(fasta_path):
        print(f"UniProt Swiss-Prot already exists: {fasta_path}")
        return fasta_path
    
    download_file(url, gz_path, "Downloading UniProt Swiss-Prot")
    decompress_gz(gz_path, fasta_path)
    
    return fasta_path


def download_go_annotations(output_dir: str = "data/raw/go", organism: str = "human"):
    """Download GO annotations (GAF file)"""
    
    # Organism-specific URLs
    gaf_urls = {
        "human": "http://geneontology.org/gene-associations/goa_human.gaf.gz",
        "mouse": "http://geneontology.org/gene-associations/mgi.gaf.gz",
        "yeast": "http://geneontology.org/gene-associations/sgd.gaf.gz",
        "all": "http://geneontology.org/gene-associations/goa_uniprot_all.gaf.gz"
    }
    
    if organism not in gaf_urls:
        print(f"Unknown organism: {organism}. Using 'all'")
        organism = "all"
    
    url = gaf_urls[organism]
    gz_path = os.path.join(output_dir, f"go_annotations_{organism}.gaf.gz")
    gaf_path = os.path.join(output_dir, f"go_annotations_{organism}.gaf")
    
    if os.path.exists(gaf_path):
        print(f"GO annotations already exist: {gaf_path}")
        return gaf_path
    
    download_file(url, gz_path, f"Downloading GO annotations ({organism})")
    decompress_gz(gz_path, gaf_path)
    
    return gaf_path


def download_go_ontology(output_dir: str = "data/raw/go"):
    """Download GO ontology (OBO file)"""
    url = "http://purl.obolibrary.org/obo/go/go-basic.obo"
    
    obo_path = os.path.join(output_dir, "go-basic.obo")
    
    if os.path.exists(obo_path):
        print(f"GO ontology already exists: {obo_path}")
        return obo_path
    
    download_file(url, obo_path, "Downloading GO ontology")
    
    return obo_path


def download_cafa5_data(output_dir: str = "data/raw/cafa5"):
    """
    Download CAFA5 competition data
    Note: This requires Kaggle API credentials
    """
    try:
        import kaggle
        
        print("Downloading CAFA5 competition data...")
        os.makedirs(output_dir, exist_ok=True)
        
        # Download competition files
        kaggle.api.competition_download_files(
            'cafa-5-protein-function-prediction',
            path=output_dir
        )
        
        print(f"CAFA5 data downloaded to: {output_dir}")
        print("Note: You may need to unzip the downloaded files")
        
        return output_dir
        
    except ImportError:
        print("Kaggle API not installed. Install with: pip install kaggle")
        print("Also configure Kaggle API credentials: https://github.com/Kaggle/kaggle-api")
        return None
    except Exception as e:
        print(f"Error downloading CAFA5 data: {e}")
        print("You can manually download from: https://www.kaggle.com/competitions/cafa-5-protein-function-prediction/data")
        return None


def download_sample_data(output_dir: str = "data/raw/sample"):
    """Download small sample dataset for testing"""
    print("Creating sample dataset...")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Create sample FASTA file
    sample_fasta = os.path.join(output_dir, "sample_proteins.fasta")
    
    sample_sequences = [
        (">sp|P12345|SAMPLE1", "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL"),
        (">sp|P67890|SAMPLE2", "MAFSAEDVLKEYDRRRRMEALLLSLYYPNDRKLLDYKEWSPPRVQVECPKAPVEWNNPPSEKGLIVGHFSGIKYKGEKAQASEVDVNKMCCWVSKFKDAMRRYQGIQTCKIPGKVLSDLDAKIKAYNLTVEGVEGFVRYSRVTKQHVAAFLKELRHSKQYENVNLIHYILTDKRVDIQHLEKDLVKDFKALVESAHRMRQGHMINVKYILYQLLKKHGHGPDGPDILTVKTGSKGVLYDDSFRKIYTDLGWKFTPL"),
        (">sp|Q11111|SAMPLE3", "MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITKDEAEKLFNQDVDAAVRGILRNAKLKPVYDSLDAVRRAALINMVFQMGETGVAGFTNSLRMLQQKRWDEAAVNLAKSRWYNQTPNRAKRVITTFRTGTWDAYKNL")
    ]
    
    with open(sample_fasta, 'w') as f:
        for header, seq in sample_sequences:
            f.write(f"{header}\n")
            # Write sequence in 60-character lines
            for i in range(0, len(seq), 60):
                f.write(f"{seq[i:i+60]}\n")
    
    print(f"Sample FASTA created: {sample_fasta}")
    
    # Create sample GAF file
    sample_gaf = os.path.join(output_dir, "sample_annotations.gaf")
    
    sample_annotations = [
        "UniProtKB\tP12345\tSAMPLE1\t\tGO:0003824\tPMID:12345678\tIDA\t\tF\tSample protein 1\t\tprotein\ttaxon:9606\t20230101\tGOC",
        "UniProtKB\tP12345\tSAMPLE1\t\tGO:0005737\tPMID:12345678\tIDA\t\tC\tSample protein 1\t\tprotein\ttaxon:9606\t20230101\tGOC",
        "UniProtKB\tP67890\tSAMPLE2\t\tGO:0005515\tPMID:87654321\tIPI\t\tF\tSample protein 2\t\tprotein\ttaxon:9606\t20230101\tGOC",
        "UniProtKB\tQ11111\tSAMPLE3\t\tGO:0016020\tPMID:11111111\tIDA\t\tC\tSample protein 3\t\tprotein\ttaxon:9606\t20230101\tGOC"
    ]
    
    with open(sample_gaf, 'w') as f:
        f.write("!gaf-version: 2.2\n")
        for line in sample_annotations:
            f.write(f"{line}\n")
    
    print(f"Sample GAF created: {sample_gaf}")
    
    return output_dir


def main():
    """Main download function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Download protein function prediction datasets')
    parser.add_argument('--output-dir', default='data/raw', help='Output directory')
    parser.add_argument('--uniprot', action='store_true', help='Download UniProt Swiss-Prot')
    parser.add_argument('--go-annotations', action='store_true', help='Download GO annotations')
    parser.add_argument('--go-ontology', action='store_true', help='Download GO ontology')
    parser.add_argument('--cafa5', action='store_true', help='Download CAFA5 data')
    parser.add_argument('--sample', action='store_true', help='Create sample dataset')
    parser.add_argument('--all', action='store_true', help='Download all datasets')
    parser.add_argument('--organism', default='human', help='Organism for GO annotations')
    
    args = parser.parse_args()
    
    print("="*60)
    print("Protein Function Prediction - Data Download")
    print("="*60)
    
    if args.all:
        args.uniprot = True
        args.go_annotations = True
        args.go_ontology = True
        args.sample = True
    
    if not any([args.uniprot, args.go_annotations, args.go_ontology, args.cafa5, args.sample]):
        print("No datasets selected. Use --all or specify individual datasets.")
        print("Run with --help for options.")
        return
    
    # Download datasets
    if args.sample:
        download_sample_data(os.path.join(args.output_dir, "sample"))
    
    if args.go_ontology:
        download_go_ontology(os.path.join(args.output_dir, "go"))
    
    if args.go_annotations:
        download_go_annotations(os.path.join(args.output_dir, "go"), args.organism)
    
    if args.uniprot:
        download_uniprot_swissprot(os.path.join(args.output_dir, "uniprot"))
    
    if args.cafa5:
        download_cafa5_data(os.path.join(args.output_dir, "cafa5"))
    
    print("="*60)
    print("Download completed!")
    print("="*60)


if __name__ == '__main__':
    main()
