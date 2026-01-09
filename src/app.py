import streamlit as st
import pandas as pd
import plotly.express as px

from text_normalizer import HindiEnglishNormalizer

st.set_page_config(
    page_title="Agricultural Feedback Normalizer",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Hide sidebar completely
st.markdown(
    """
    <style>
    [data-testid="stSidebar"] {display: none;}
    [data-testid="collapsedControl"] {display: none;}
    
    .main-header {font-size: 3rem !important; font-weight: 700; color: #2d8659;}
    .sub-header {font-size: 1.3rem; color: #4a7c59;}
    .metric-container {background: linear-gradient(135deg, #f0f8f5 0%, #e8f5e8 100%);}
    .interactive-card {background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%); 
                       border-radius: 16px; padding: 1.5rem; box-shadow: 0 4px 20px rgba(0,0,0,0.08);}
    .concept-card {background: linear-gradient(135deg, #2d8659 0%, #4a7c59 100%); 
                   color: white; border-radius: 12px; padding: 1rem;}
    </style>
    """,
    unsafe_allow_html=True
)

# Single global normalizer
if 'normalizer' not in st.session_state:
    st.session_state.normalizer = HindiEnglishNormalizer()

# Header
st.markdown("""
    <div style='text-align:center; padding: 2rem;'>
        <h1 class='main-header'>🌾 Agricultural Feedback Normalizer</h1>
        <p style='color: #666; font-size: 1.2rem; margin-top: -1rem;'>Intelligent analysis of village crop feedback</p>
    </div>
""", unsafe_allow_html=True)

st.divider()

# Clean Layout - Input + Dictionary
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown('<div class="interactive-card">', unsafe_allow_html=True)
    st.markdown('<h3 class="sub-header">📝 Input Feedback</h3>', unsafe_allow_html=True)
    
    feedback_text = st.text_area(
        "Enter feedback text (Hindi, English, or Romanized Hindi)",
        value="",
        placeholder="पानी का सप्लाई अच्छा है, khad mil gai, fasal badhiya ho gayi.",
        height=160,
        help="Supports Hindi (Devanagari), English, Romanized Hindi (Hinglish)"
    )
    
    # Single Analyze button (removed "Use Sample")
    run_btn = st.button("🚀 Analyze Feedback", type="primary", use_container_width=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="interactive-card">', unsafe_allow_html=True)
    st.markdown('<h3 class="sub-header">📚 Concept Dictionary</h3>', unsafe_allow_html=True)
    
    normalizer = st.session_state.normalizer
    
    # Interactive concept cards
    concept_cols = st.columns(3)
    concept_keys = list(normalizer.concept_mappings.keys())[:3]
    
    for i, key in enumerate(concept_keys):
        with concept_cols[i]:
            mapping = normalizer.concept_mappings[key]
            st.markdown(f"""
                <div class="concept-card">
                    <h4 style='margin: 0 0 0.5rem 0;'>{mapping['concept']}</h4>
                    <p style='font-size: 0.9rem; opacity: 0.9; margin: 0;'>{mapping['category']}</p>
                </div>
            """, unsafe_allow_html=True)
    
    # Toggle to show all concepts
    if st.button("👁️ View All Concepts", key="show_all_concepts"):
        st.session_state.show_all = not getattr(st.session_state, 'show_all', False)
    
    if hasattr(st.session_state, 'show_all') and st.session_state.show_all:
        st.caption("**All variants:**")
        for _, mapping in normalizer.concept_mappings.items():
            st.caption(f"• {mapping['concept']}: {', '.join(mapping['variants'][:3])}...")
    
    st.markdown('</div>', unsafe_allow_html=True)

st.divider()

# Results Section - Clean & Simple
if run_btn and feedback_text.strip():
    with st.spinner("🔍 Analyzing feedback..."):
        normalizer = st.session_state.normalizer
        result = normalizer.normalize(feedback_text)
    
    if not result['success']:
        st.error(f"Error: {result['error']}")
    else:
        # Results Header - Clean metrics
        st.markdown('<div class="interactive-card">', unsafe_allow_html=True)
        st.markdown('<h3 class="sub-header">📊 Analysis Results</h3>', unsafe_allow_html=True)
        
        script_labels = {
            'hindi': ' Hindi (Devanagari)',
            'english': ' English',
            'mixed': ' Code-Mixed',
            'romanized_hindi': '🇮🇳 Romanized Hindi'
        }
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Script", script_labels.get(result['script_detected'], "Unknown"))
        with col2:
            st.metric("Concepts", result['statistics']['concepts_found'])
        with col3:
            st.metric("Tokens", result['statistics']['total_tokens'])
        with col4:
            st.metric("Confidence", f"{result['statistics']['average_confidence']:.1f}%")
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Concepts Section
        if result['concepts']:
            st.markdown('<div class="interactive-card">', unsafe_allow_html=True)
            st.markdown('<h4 class="sub-header">🎯 Detected Agricultural Concepts</h4>', unsafe_allow_html=True)
            
            concept_rows = []
            for c in result['concepts']:
                concept_rows.append({
                    "Concept": c['concept'],
                    "Category": c['category'],
                    "Confidence": f"{c['confidence']}%",
                    "Matched": c['matched_variant']
                })
            df_concepts = pd.DataFrame(concept_rows)
            st.dataframe(df_concepts, use_container_width=True, hide_index=True)
            
            # Interactive chart
            counts = df_concepts['Concept'].value_counts()
            fig = px.bar(
                counts,
                x=counts.index,
                y=counts.values,
                labels={'x': 'Concept', 'y': 'Frequency'},
                title="Concept Distribution",
                color_discrete_sequence=['#2d8659', '#4a7c59']
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Tokens Section
        if result['tokens']:
            st.markdown('<div class="interactive-card">', unsafe_allow_html=True)
            st.markdown('<h4 class="sub-header">🔤 Token Analysis</h4>', unsafe_allow_html=True)
            
            token_rows = []
            for t in result['tokens']:
                m = t['match']
                token_rows.append({
                    "Token": t['token'],
                    "Stopword": "✅" if t['is_stopword'] else "❌",
                    "Concept": m['concept'] if m else "—",
                    "Confidence": f"{m['confidence']}%" if m else "—",
                    "English": t.get('english_translation', "—")
                })
            df_tokens = pd.DataFrame(token_rows)
            st.dataframe(df_tokens, use_container_width=True, hide_index=True)
            st.markdown('</div>', unsafe_allow_html=True)
        
        # No concepts or tokens
        if not result['concepts'] and not result['tokens']:
            st.info("📭 No agricultural concepts detected in this feedback.")
        
        # Additional stats
        st.markdown('<div class="interactive-card">', unsafe_allow_html=True)
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            st.metric("Unique Concepts", result['statistics']['unique_concepts'])
        with col_s2:
            st.metric("Stopwords Removed", result['statistics']['stopwords_removed'])
        st.markdown('</div>', unsafe_allow_html=True)

else:
    if run_btn and not feedback_text.strip():
        st.warning("⚠️ Please enter some feedback text to analyze.")

# Clean Footer
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#888;font-size:0.9rem;'>Built for agricultural feedback analysis</div>",
    unsafe_allow_html=True
)
