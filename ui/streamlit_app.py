"""
Streamlit web interface for protein function prediction
Interactive dashboard for sequence input and result visualization
"""

import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, List
import time


# Page configuration
st.set_page_config(
    page_title="Protein Function Predictor",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API configuration
try:
    API_URL = st.secrets.get("API_URL", "http://localhost:8000")
except Exception:
    API_URL = "http://localhost:8000"


def check_api_health():
    """Check if API is available"""
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        return response.status_code == 200
    except:
        return False


def get_model_info():
    """Get model information from API"""
    try:
        response = requests.get(f"{API_URL}/model/info", timeout=5)
        if response.status_code == 200:
            return response.json()
    except:
        pass
    return None


def predict_function(sequence: str, threshold: float = 0.5, top_k: int = 10):
    """Make prediction via API"""
    try:
        payload = {
            "sequence": sequence,
            "confidence_threshold": threshold,
            "include_hierarchy": True,
            "top_k": top_k
        }
        
        response = requests.post(
            f"{API_URL}/predict",
            json=payload,
            timeout=60
        )
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"API Error: {response.json().get('detail', 'Unknown error')}")
            return None
    
    except Exception as e:
        st.error(f"Request failed: {str(e)}")
        return None


def display_predictions(predictions: Dict, domain: str):
    """Display predictions for a domain"""
    if not predictions or domain not in predictions:
        st.info(f"No {domain} predictions above threshold")
        return
    
    domain_preds = predictions[domain]
    
    if not domain_preds:
        st.info(f"No {domain} predictions above threshold")
        return
    
    # Create DataFrame
    df = pd.DataFrame([
        {
            "GO Term": pred["go_id"],
            "Description": pred["go_name"],
            "Confidence": pred["confidence"],
            "Parents": ", ".join(pred.get("parents", [])[:3]) if pred.get("parents") else "N/A"
        }
        for pred in domain_preds
    ])
    
    # Display table
    st.dataframe(
        df,
        use_container_width=True,
        column_config={
            "Confidence": st.column_config.ProgressColumn(
                "Confidence",
                min_value=0,
                max_value=1,
                format="%.3f"
            )
        },
        hide_index=True
    )
    
    # Confidence distribution plot
    if len(df) > 0:
        fig = px.bar(
            df.head(10),
            x="Confidence",
            y="GO Term",
            orientation='h',
            title=f"Top 10 {domain} Predictions",
            labels={"Confidence": "Confidence Score", "GO Term": "GO Term ID"}
        )
        fig.update_layout(height=400, yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig, use_container_width=True)


def display_summary_stats(result: Dict):
    """Display summary statistics"""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Sequence Length", result["sequence_length"])
    
    with col2:
        total_preds = sum(
            len(result["predictions"].get(domain, []))
            for domain in ["MF", "BP", "CC"]
        )
        st.metric("Total Predictions", total_preds)
    
    with col3:
        st.metric("Processing Time", f"{result['processing_time']:.2f}s")
    
    with col4:
        st.metric("Model Version", result["model_version"])


def main():
    """Main Streamlit app"""
    
    # Header
    st.title("🧬 Protein Function Prediction")
    st.markdown("Predict Gene Ontology (GO) terms from amino acid sequences using deep learning")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Check API status
        api_status = check_api_health()
        if api_status:
            st.success("✅ API Connected")
            
            # Get model info
            model_info = get_model_info()
            if model_info:
                st.info(f"**Model:** {model_info['model_type']}")
                st.info(f"**GO Terms:** MF: {model_info['go_terms']['MF']}, "
                       f"BP: {model_info['go_terms']['BP']}, "
                       f"CC: {model_info['go_terms']['CC']}")
        else:
            st.error("❌ API Unavailable")
            st.warning("Please start the API server")
        
        st.divider()
        
        # Prediction parameters
        st.subheader("Prediction Parameters")
        
        confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.1,
            max_value=0.9,
            value=0.5,
            step=0.05,
            help="Minimum confidence score for predictions"
        )
        
        top_k = st.number_input(
            "Top K Predictions",
            min_value=5,
            max_value=50,
            value=10,
            step=5,
            help="Maximum number of predictions per domain"
        )
        
        st.divider()
        
        # Example sequences
        st.subheader("📝 Example Sequences")
        
        examples = {
            "Kinase": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL",
            "Transcription Factor": "MAFSAEDVLKEYDRRRRMEALLLSLYYPNDRKLLDYKEWSPPRVQVECPKAPVEWNNPPSEKGLIVGHFSGIKYKGEKAQASEVDVNKMCCWVSKFKDAMRRYQGIQTCKIPGKVLSDLDAKIKAYNLTVEGVEGFVRYSRVTKQHVAAFLKELRHSKQYENVNLIHYILTDKRVDIQHLEKDLVKDFKALVESAHRMRQGHMINVKYILYQLLKKHGHGPDGPDILTVKTGSKGVLYDDSFRKIYTDLGWKFTPL",
            "Membrane Protein": "MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITKDEAEKLFNQDVDAAVRGILRNAKLKPVYDSLDAVRRAALINMVFQMGETGVAGFTNSLRMLQQKRWDEAAVNLAKSRWYNQTPNRAKRVITTFRTGTWDAYKNL"
        }
        
        selected_example = st.selectbox(
            "Load Example",
            options=[""] + list(examples.keys())
        )
    
    # Main content
    tab1, tab2, tab3 = st.tabs(["🔬 Predict", "📊 Results", "ℹ️ About"])
    
    with tab1:
        st.header("Input Protein Sequence")
        
        # Sequence input
        if selected_example and selected_example in examples:
            default_sequence = examples[selected_example]
        else:
            default_sequence = ""
        
        sequence_input = st.text_area(
            "Enter amino acid sequence (FASTA format or plain sequence)",
            value=default_sequence,
            height=150,
            placeholder="MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL"
        )
        
        # Clean sequence (remove FASTA header if present)
        if sequence_input.startswith('>'):
            lines = sequence_input.split('\n')
            sequence_input = ''.join(lines[1:])
        
        # Predict button
        col1, col2, col3 = st.columns([1, 1, 2])
        with col1:
            predict_button = st.button("🚀 Predict Function", type="primary", use_container_width=True)
        with col2:
            clear_button = st.button("🗑️ Clear", use_container_width=True)
        
        if clear_button:
            st.rerun()
        
        if predict_button:
            if not api_status:
                st.error("API is not available. Please start the API server.")
            elif not sequence_input or len(sequence_input.strip()) < 10:
                st.error("Please enter a valid protein sequence (minimum 10 amino acids)")
            else:
                with st.spinner("Analyzing protein sequence..."):
                    result = predict_function(
                        sequence_input.strip(),
                        confidence_threshold,
                        top_k
                    )
                
                if result:
                    # Store result in session state
                    st.session_state['last_result'] = result
                    st.success("✅ Prediction completed!")
                    st.info("Switch to the 'Results' tab to view detailed predictions")
    
    with tab2:
        st.header("Prediction Results")
        
        if 'last_result' in st.session_state:
            result = st.session_state['last_result']
            
            # Summary statistics
            display_summary_stats(result)
            
            st.divider()
            
            # Domain-specific predictions
            mf_tab, bp_tab, cc_tab = st.tabs([
                "🔬 Molecular Function (MF)",
                "🔄 Biological Process (BP)",
                "📍 Cellular Component (CC)"
            ])
            
            with mf_tab:
                st.subheader("Molecular Function Predictions")
                st.markdown("*What the protein does at the molecular level*")
                display_predictions(result["predictions"], "MF")
            
            with bp_tab:
                st.subheader("Biological Process Predictions")
                st.markdown("*Which biological processes the protein participates in*")
                display_predictions(result["predictions"], "BP")
            
            with cc_tab:
                st.subheader("Cellular Component Predictions")
                st.markdown("*Where the protein is located in the cell*")
                display_predictions(result["predictions"], "CC")
            
            # Download results
            st.divider()
            st.subheader("📥 Download Results")
            
            # Convert to downloadable format
            all_predictions = []
            for domain in ["MF", "BP", "CC"]:
                for pred in result["predictions"].get(domain, []):
                    all_predictions.append({
                        "Domain": domain,
                        "GO_Term": pred["go_id"],
                        "Description": pred["go_name"],
                        "Confidence": pred["confidence"]
                    })
            
            if all_predictions:
                df_download = pd.DataFrame(all_predictions)
                csv = df_download.to_csv(index=False)
                
                st.download_button(
                    label="Download as CSV",
                    data=csv,
                    file_name="protein_function_predictions.csv",
                    mime="text/csv"
                )
        else:
            st.info("No predictions yet. Go to the 'Predict' tab to analyze a protein sequence.")
    
    with tab3:
        st.header("About This Tool")
        
        st.markdown("""
        ### Protein Function Prediction System
        
        This tool uses deep learning to predict Gene Ontology (GO) terms from protein amino acid sequences.
        
        #### Features:
        - **Multi-modal Architecture**: Combines ESM2 protein language model embeddings with k-mer features and physicochemical properties
        - **Hierarchical Prediction**: Respects GO term hierarchy relationships
        - **Three GO Domains**:
          - **Molecular Function (MF)**: Enzymatic activities, binding functions
          - **Biological Process (BP)**: Metabolic pathways, cellular processes
          - **Cellular Component (CC)**: Subcellular localization
        
        #### How to Use:
        1. Enter or paste a protein amino acid sequence
        2. Adjust confidence threshold and top K parameters
        3. Click "Predict Function"
        4. View results in the Results tab
        5. Download predictions as CSV
        
        #### Model Information:
        - Based on CAFA5 competition methodologies
        - Trained on UniProt/Swiss-Prot and GO annotations
        - Uses ESM2 transformer model for sequence embeddings
        
        #### Citation:
        If you use this tool in your research, please cite the relevant papers and this repository.
        
        #### Support:
        For issues or questions, please visit our GitHub repository.
        """)
        
        st.divider()
        
        st.markdown("""
        ### GO Term Domains Explained
        
        **Molecular Function (MF)**
        - Describes activities at the molecular level
        - Examples: kinase activity, DNA binding, transporter activity
        
        **Biological Process (BP)**
        - Describes larger biological programs
        - Examples: cell division, signal transduction, metabolism
        
        **Cellular Component (CC)**
        - Describes locations in the cell
        - Examples: nucleus, mitochondrion, plasma membrane
        """)


if __name__ == "__main__":
    main()
