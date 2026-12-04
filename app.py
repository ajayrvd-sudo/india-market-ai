import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from io import StringIO
st.set_page_config(page_title='India Market AI',page_icon='📈',layout='wide')
st.title('📈 India Market AI')
st.caption('Research prototype • NSE equities • No order execution')
@st.cache_data(ttl=300)
def prices(symbol,mode):
    p,i=('5d','5m') if mode=='Intraday' else ('2y','1d')
    d=yf.Ticker(symbol).history(period=p,interval=i,auto_adjust=True)
    return d.dropna(subset=['Close','High','Low','Volume'])
@st.cache_data(ttl=86400)
def fundamentals(symbol):
    return yf.Ticker(symbol).info

def analyze(d,mode):
    d=d.copy(); c=d.Close
    for n in (20,50,200): d[f'EMA{n}']=c.ewm(span=n,adjust=False,min_periods=n).mean()
    delta=c.diff(); g=delta.clip(lower=0).ewm(alpha=1/14,adjust=False,min_periods=14).mean(); l=(-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    d['RSI']=100-100/(1+g/l.replace(0,np.nan)); d.loc[(l==0)&(g>0),'RSI']=100; d.loc[(l==0)&(g==0),'RSI']=50
    d['MACD']=c.ewm(span=12,adjust=False).mean()-c.ewm(span=26,adjust=False).mean(); d['Signal']=d.MACD.ewm(span=9,adjust=False).mean()
    tr=pd.concat([d.High-d.Low,(d.High-c.shift()).abs(),(d.Low-c.shift()).abs()],axis=1).max(axis=1)
    d['ATR']=tr.ewm(alpha=1/14,adjust=False,min_periods=14).mean(); d['Volume ratio']=d.Volume/d.Volume.shift().rolling(20).mean().replace(0,np.nan)
    d['Support']=d.Low.shift().rolling(20).min(); d['Resistance']=d.High.shift().rolling(20).max()
    a=d.iloc[-1]; slow='EMA200' if mode=='Long-term' else 'EMA50'
    if pd.isna(a[[slow,'EMA20','RSI','ATR','Support','Resistance']]).any() or len(d)<50: raise ValueError('Insufficient indicator history')
    tests=[(a.Close>a[slow],30,'Price above trend EMA'),(a.EMA20>a[slow],20,'Fast EMA above trend EMA'),(a.MACD>a.Signal,20,'MACD above signal'),(50<=a.RSI<=70,15,'RSI in positive momentum zone'),(a.Close>a.Resistance,15,'Breakout above prior 20-bar high')]
    score=sum(w for ok,w,_ in tests if ok); bearish=a.Close<a[slow] and a.MACD<a.Signal
    signal='BUY' if score>=75 and a.RSI<=75 else 'SELL' if score<=30 and bearish else 'HOLD' if score>=50 else 'WAIT'
    return d,a,score,signal,tests
mode=st.radio('Trading mode',['Intraday','Swing','Long-term'],horizontal=True)
raw=st.text_input('NSE symbols (comma separated; up to 20 per scan)','RELIANCE, HDFCBANK, TCS')
upload=st.file_uploader('Optional NSE equity CSV (SYMBOL column)',type='csv')
if upload:
    try:
        u=pd.read_csv(upload); u.columns=u.columns.str.strip().str.upper(); universe=u['SYMBOL'].dropna().astype(str).unique().tolist(); st.caption(f'{len(universe)} symbols loaded. Select a batch of up to 20.')
        start=st.number_input('Batch start (zero-based)',0,max(0,len(universe)-1),0); raw=','.join(universe[start:start+20])
    except Exception as e: st.error(f'CSV error: {e}')
if st.button('Run analysis',type='primary'):
    results=[]; details={}
    symbols=list(dict.fromkeys(s.strip().upper().removesuffix('.NS')+'.NS' for s in raw.split(',') if s.strip()))[:20]
    for symbol in symbols:
        try:
            d=prices(symbol,mode)
            if mode=='Intraday': d=d.iloc[:-1] # avoid latest potentially incomplete bar
            if d.empty: raise ValueError('No data returned')
            d,a,score,signal,tests=analyze(d,mode)
            results.append({'Symbol':symbol,'Price':round(a.Close,2),'Score / 100':score,'Signal':signal,'RSI':round(a.RSI,1),'Data timestamp':str(d.index[-1])}); details[symbol]=(d,a,tests,signal)
        except Exception as e: st.warning(f'{symbol}: {e}')
    st.session_state['results']=results; st.session_state['details']=details; st.session_state['mode']=mode
if st.session_state.get('results'):
    st.caption('Results for '+st.session_state['mode']+' • Score is not a probability of profit')
    st.dataframe(pd.DataFrame(st.session_state.results).sort_values('Score / 100',ascending=False),hide_index=True,use_container_width=True)
    symbol=st.selectbox('Deep dive',list(st.session_state.details)); d,a,tests,signal=st.session_state.details[symbol]
    st.line_chart(d[['Close','EMA20','EMA50','EMA200']].tail(200)); st.line_chart(d[['RSI']].tail(100))
    st.write('Signal factors:')
    for ok,w,label in tests: st.write(('✓' if ok else '✗')+' '+label+f' ({w} points)')
    st.write({'Support':round(a.Support,2),'Resistance':round(a.Resistance,2),'ATR':round(a.ATR,2),'Volume ratio':round(a['Volume ratio'],2)})
    if signal=='BUY':
        risk=2*a.ATR; st.write({'Illustrative entry':round(a.Close,2),'Stop':round(max(0,a.Close-risk),2),'2R target':round(a.Close+2*risk,2)})
    if st.button('Load company fundamentals'):
        try:
            f=fundamentals(symbol); st.write({k:f.get(k,'Unavailable') for k in ['trailingPE','returnOnEquity','debtToEquity','revenueGrowth','earningsGrowth','marketCap']})
        except Exception as e: st.warning(str(e))
    st.download_button('Export scan CSV',pd.DataFrame(st.session_state.results).to_csv(index=False),'scan.csv','text/csv')
st.info('Data may be delayed, missing or stale. Daily bars may be incomplete during market hours. Signals are unvalidated technical heuristics, including in long-term mode; fundamentals are displayed separately. SELL means bearish/exit review, not a short order. No live execution, news analysis or backtesting yet.')
