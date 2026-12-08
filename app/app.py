"""Two-tab deposit portfolio dashboard; run locally or in Databricks Apps."""
import json
import os
from pathlib import Path
from textwrap import wrap
import numpy as np
import pandas as pd
from dash import Dash, dcc, html, dash_table, Input, Output, State
import plotly.graph_objects as go
from engine import compare, explain_t1, forecast
from model_details import coefficient_rows, equation_audit
from insights import BANKS, LEVERS, market_snapshot, market_trend, portfolio_drivers, effect_curve, lever_value, lever_label

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get('LOCAL_DATA_DIR', HERE/'demo_data'))
if not (DATA/'model.json').exists():
    DATA = HERE/'demo_data'
required = ['model.json','scoring.csv.gz','history.csv.gz','ca_accounts.csv.gz','fd_accounts.csv.gz','loans.csv.gz','competitor.csv.gz','market_history.csv.gz']
missing = [name for name in required if not (DATA/name).is_file()]
if missing:
    raise FileNotFoundError(f'Incomplete V2.2 demo_data at {DATA}: {missing}. Deploy the entire app folder.')
MODEL = json.loads((DATA/'model.json').read_text())
SCORE = pd.read_csv(DATA/'scoring.csv.gz', dtype={'cif_key':str})
HISTORY = pd.read_csv(DATA/'history.csv.gz', dtype={'cif_key':str})
CA = pd.read_csv(DATA/'ca_accounts.csv.gz')
FD = pd.read_csv(DATA/'fd_accounts.csv.gz')
LOANS = pd.read_csv(DATA/'loans.csv.gz')
PEERS = pd.read_csv(DATA/'competitor.csv.gz')
MARKET = pd.read_csv(DATA/'market_history.csv.gz')
if 'opr_pct' not in PEERS.columns:
    raise ValueError('Old V2 competitor.csv.gz detected. Deploy the updated V2.1 demo_data folder.')
NAVY='#163d45'; TEAL='#087f75'; PALE='#a7b8c2'; RED='#bd554e'; INK='#17323b'; GRID='#e7edef'
RATE_MIN = float(np.floor(SCORE.ca_rate_pct.min()*10)/10)
RATE_MAX = float(np.ceil(SCORE.ca_rate_pct.max()*10)/10)
DELTA_MIN=MODEL['rate_delta_min']; DELTA_MAX=MODEL['rate_delta_max']
app = Dash(__name__, title='Deposit portfolio | Simulator', assets_folder=str(HERE/'assets'))
server = app.server

@server.get('/health')
def health():
    return {'status':'ok','model':MODEL['model_version']}

def money(v, signed=False):
    if not np.isfinite(v): return '—'
    a=abs(v); sign='−' if v<0 else ('+' if signed and v>0 else '')
    return sign+'RM '+(f'{a/1e9:,.2f}b' if a>=1e9 else f'{a/1e6:,.2f}m' if a>=1e6 else f'{a/1e3:,.1f}k' if a>=1e3 else f'{a:,.0f}')

def kpi(label,value,foot=''):
    return html.Div([html.Div(label,className='kpi-label'),html.Div(value,className='kpi-value'),html.Div(foot,className='kpi-foot')],className='kpi')

def card(title,subtitle,body):
    return html.Section([html.H3(title),html.P(subtitle,className='subtext'),body],className='panel')

def style_fig(fig,height=310):
    fig.update_layout(template='plotly_white',height=height,margin=dict(l=12,r=15,t=15,b=12),font=dict(family='Arial, sans-serif',color=INK,size=12),paper_bgcolor='white',plot_bgcolor='white',legend=dict(orientation='h',y=1,yref='container',yanchor='top',x=0,xanchor='left'),hoverlabel=dict(bgcolor='white'),bargap=.30)
    fig.update_yaxes(gridcolor=GRID,automargin=True,zerolinecolor='#b9c6c9')
    fig.update_xaxes(gridcolor=GRID,automargin=True,zerolinecolor='#b9c6c9')
    # Multiline category labels leave usable plotting space on narrow screens.
    categories=list(dict.fromkeys(str(y) for trace in fig.data if trace.type=='bar' and trace.orientation=='h' for y in trace.y))
    if categories:
        fig.update_yaxes(tickmode='array',tickvals=categories,ticktext=['<br>'.join(wrap(y,20)) for y in categories])
    return fig

def blank(msg='No customers match these filters.'):
    fig=go.Figure(); fig.add_annotation(text=msg,x=.5,y=.5,xref='paper',yref='paper',showarrow=False); fig.update_xaxes(visible=False); fig.update_yaxes(visible=False); return style_fig(fig)

def graph(id=None,fig=None):
    # Let Plotly resize with its card, including after a hidden tab is shown.
    # responsive=True clears layout.height, so keep the intended height in CSS.
    height=fig.layout.height if fig is not None and fig.layout.height else {'portfolio-drivers':390,'market-snapshot':300,'market-trend':300}.get(id,310)
    kwargs={'responsive':True,'config':{'displayModeBar':False,'responsive':True},'className':'graph','style':{'height':height,'width':'100%'}}
    if id: kwargs['id']=id
    if fig is not None: kwargs['figure']=fig
    return dcc.Graph(**kwargs)

def drop(id,values):
    return dcc.Dropdown(id=id,options=[{'label':'All','value':'All'}]+[{'label':str(x),'value':str(x)} for x in sorted(values)],value='All',clearable=False)

def label(name,component):
    return html.Div([html.Label(name),component],className='control')

COLUMNS=[('Customer','cif_key','text'),('SBU','sbu','text'),('Sector','sector','text'),('CA avg (RM)','ca_avg_balance','numeric'),('FD avg (RM)','fd_avg_balance','numeric'),('Loan repayment (RM)','monthly_loan_repayment','numeric'),('Current rate (%)','ca_rate_pct','numeric'),('Simulated rate (%)','scenario_rate_pct','numeric'),('T+1 baseline movement (RM)','baseline_move_t1','numeric'),('T+1 simulated movement (RM)','scenario_move_t1','numeric'),('T+1 additional balance (RM)','lift_t1','numeric'),('T+2 baseline movement (RM)','baseline_move_t2','numeric'),('T+2 simulated movement (RM)','scenario_move_t2','numeric'),('T+2 additional balance (RM)','lift_t2','numeric')]

def table_columns(spec):
    return [dict(name=name,id=key,type=typ,**({'format':{'specifier':',.2f' if 'rate' in key else ',.0f'}} if typ=='numeric' else {})) for name,key,typ in spec]

def table_style():
    return dict(style_table={'overflowX':'auto'},style_header={'backgroundColor':'#f0f5f5','color':INK,'fontWeight':'600','border':'0','padding':'10px'},style_cell={'fontFamily':'Arial, sans-serif','fontSize':'12px','padding':'10px','border':'0','borderBottom':'1px solid #edf1f2','textAlign':'right','minWidth':'75px','maxWidth':'220px','whiteSpace':'normal'},style_cell_conditional=[{'if':{'column_type':'text'},'textAlign':'left'}],style_data_conditional=[{'if':{'state':'selected'},'backgroundColor':'#e2f3ed','border':'1px solid #92c9ba'},{'if':{'row_index':'odd'},'backgroundColor':'#fbfcfc'}])

def details_table(df,spec):
    return dash_table.DataTable(data=df[[key for _,key,_ in spec]].round(3).to_dict('records'),columns=table_columns(spec),page_size=6,sort_action='native',**table_style())

def model_specification():
    rows=coefficient_rows(MODEL)
    eq='g = αᵢ '+ ' '.join(f"{r['coefficient']:+.4f} × X{j}" for j,r in enumerate(rows,1))
    cb=MODEL['coefficients']['rate_advantage_pp']; eb=cb+MODEL['coefficients']['eb_rate_advantage_pp']
    return html.Details([
        html.Summary('Panel regression equation & fitted coefficients'),
        html.P(f"{MODEL['model_version']} · {MODEL['training_rows']:,} training observations · {MODEL['training_customers']:,} customers · Training outcomes through {MODEL['train_outcome_end']}",className='subtext'),
        html.Div(eq,className='model-equation'),
        html.P('g is predicted monthly normalized CA balance movement (%). αᵢ is the fitted customer-specific intercept. Exposure E = max(starting CA average balance, RM10,000). Predicted next balance = max(0, starting balance + E × g / 100). T+2 repeats this calculation using updated T+1 balance and previous movement.',className='subtext'),
        html.Div(html.Table([html.Thead(html.Tr([html.Th('Term'),html.Th('Driver / unit'),html.Th('Coefficient'),html.Th('Example change'),html.Th('Change in g (pp)')])),html.Tbody([html.Tr([html.Td(f'X{j}'),html.Td([html.Strong(r['driver']),html.Br(),html.Small(r['definition'])]),html.Td(f"{r['coefficient']:+.4f}"),html.Td(r['example']),html.Td(f"{r['effect_pp']:+.4f}")]) for j,r in enumerate(rows,1)])],className='model-table'),className='model-scroll'),
        html.Div([kpi('CB rate slope',f'{cb:.4f}','pp movement per 1 pp rate change'),kpi('EB rate slope',f'{eb:.4f}','Base + EB interaction')],className='two-grid'),
        html.P('Coefficients are shared across customers; EB has an additional rate interaction. SBU/sector filters do not refit the model. Coefficients have different units and should not be ranked as feature importance. The stored model does not include standard errors or confidence intervals. OPR is context only. Estimates are associations from synthetic data, not causal effects.',className='footnote')
    ],className='panel model-details')


def customer_equation(df,delta):
    audits=equation_audit(df,delta,MODEL)
    sections=[]
    for a in audits:
        terms=[html.Tr([html.Td('Customer intercept (αᵢ)'),html.Td('—'),html.Td('—'),html.Td(f"{a['alpha']:+.5f}")])]
        terms += [html.Tr([html.Td(f"X{j} · {r['driver']}"),html.Td(f"{t['value']:.5f}"),html.Td(f"{t['coefficient']:+.5f}"),html.Td(f"{t['product']:+.5f}")]) for j,(r,t) in enumerate(zip(coefficient_rows(MODEL),a['terms']),1)]
        sections.append(html.Div([html.H3(f"T+{a['horizon']} · one-month calculation"),html.Div(html.Table([html.Thead(html.Tr([html.Th('Term'),html.Th('Feature value'),html.Th('Coefficient'),html.Th('Contribution to g (pp)')])),html.Tbody(terms+[html.Tr([html.Th('Predicted g (%)'),html.Td(''),html.Td(''),html.Th(f"{a['growth']:+.5f}")])])],className='model-table'),className='model-scroll'),html.Div(f"Start RM {a['opening']:,.2f} + exposure RM {a['exposure']:,.2f} × ({a['growth']:+.5f} / 100) = raw RM {a['raw_balance']:,.2f}",className='model-equation'),html.P(f"Forecast balance RM {a['balance']:,.2f} · One-month movement RM {a['movement']:+,.2f} · Nonnegative balance adjustment RM {a['floor_adjustment']:,.2f}",className='subtext')]))
    return html.Details([html.Summary('Show this customer’s regression calculation'),html.P('Uncentered equation terms. Unlike the driver chart (centered around training averages), this table shows the literal fitted equation. T+2 uses the updated first-month inputs, and its one-month movement is not cumulative.',className='subtext'),html.Div(sections,className='two-grid')],className='panel model-details')

# ============================================================
# CUSTOMER TABLE - FORECAST INFORMATION
# ============================================================

def forecast_information():

    example_rows = [
        ('Baseline forecast balance', '95,000', '90,000'),
        ('Simulated forecast balance', '98,000', '96,000'),
        ('Baseline movement', '-5,000', '-10,000'),
        ('Simulated movement', '-2,000', '-4,000'),
        ('Additional balance', '+3,000', '+6,000')
    ]

    return html.Details([
        html.Summary('ⓘ How to interpret the forecast columns'),

        html.H4('Understanding the forecast'),

        html.Ul([
            html.Li([
                html.Strong('Baseline movement: '),
                'Expected change in CA average balance if the current interest rate remains unchanged.'
            ]),
            html.Li([
                html.Strong('Simulated movement: '),
                'Expected change in CA average balance after applying the selected interest rate adjustment.'
            ]),
            html.Li([
                html.Strong('Additional balance: '),
                'Simulated forecast balance minus baseline forecast balance.'
            ]),
            html.Li([
                html.Strong('Positive / negative movement: '),
                'Positive means an expected increase in average balance. Negative means an expected decrease.'
            ])
        ]),

        html.H4('Illustrative customer example'),

        html.Div([
            kpi('Current CA average balance', 'RM100,000'),
            kpi('Interest rate', '1.00% → 1.10%')
        ], className='two-grid'),

        html.Div(html.Table([
            html.Thead(html.Tr([
                html.Th('Forecast metric (RM)'),
                html.Th('T+1'),
                html.Th('T+2')
            ])),
            html.Tbody([
                html.Tr([
                    html.Td(name),
                    html.Td(t1),
                    html.Td(t2)
                ]) for name, t1, t2 in example_rows
            ])
        ], className='model-table'),className='model-scroll'),

        html.H4('How to interpret this example'),

        html.P(
            'Without a rate increase, the customer is expected to '
            'reduce their CA average balance by RM5,000 at T+1.'
        ),

        html.P(
            'After increasing the interest rate from 1.00% to 1.10%, '
            'the expected reduction becomes RM2,000.'
        ),

        html.P([
            'Therefore, the additional balance retained is ',
            html.Strong('RM3,000 at T+1'),
            ' and ',
            html.Strong('RM6,000 at T+2.'),
            ' The customer may still reduce their balance, '
            'but the expected reduction is smaller.'
        ]),

        html.P(
            'Note: T+1 and T+2 movements are measured relative to '
            'the current month. Do not add T+1 and T+2 additional '
            'balances together. Average balance movement is not '
            'actual transaction-level cash inflow or outflow.',
            className='footnote'
        )
    ], className='panel model-details')

app.layout=html.Div([
    html.Header([html.Div([html.Div('TREASURY ANALYTICS',className='eyebrow'),html.H1('Deposit portfolio'),html.P('CA average-balance and pricing simulator',className='header-sub')]),html.Div([html.Span('SYNTHETIC DEMO',className='mock'),html.Div('As of Oct 2026',className='asof')],className='header-right')],className='top'),
    html.Main([
        html.Section([html.Div([label('SBU',drop('sbu',SCORE.sbu.unique())),label('Sector',drop('sector',SCORE.sector.unique())),label('Current CA rate band (% p.a.)',dcc.RangeSlider(RATE_MIN,RATE_MAX,.05,value=[RATE_MIN,RATE_MAX],id='rate-band',marks={RATE_MIN:f'{RATE_MIN:.1f}%',RATE_MAX:f'{RATE_MAX:.1f}%'},tooltip={'placement':'bottom','always_visible':False},allowCross=False))],className='filters'),html.Div([html.Div([html.Label('Adjust CA rate'),html.Div(id='delta-label',className='delta')]),dcc.Slider(DELTA_MIN,DELTA_MAX,.05,value=.10,id='delta',marks={-.2:'−0.20%',0:'0%',.25:'+0.25%',.5:'+0.50%'},tooltip={'placement':'bottom'})],className='scenario-control')],className='control-panel'),
        html.Div(id='support',className='notice'),
        dcc.Tabs(id='tabs',value='portfolio',className='tabs',mobile_breakpoint=0,children=[dcc.Tab(label='Portfolio overview',value='portfolio',className='tab',selected_className='tab-selected'),dcc.Tab(label='Customer & account',value='customer',className='tab',selected_className='tab-selected')]),
        html.Div(id='portfolio-page',children=[html.Div(id='portfolio-kpis',className='kpi-grid'),html.Div([card('Projected CA average balance','Current-rate forecast vs simulated-rate forecast.',graph('balance-chart')),card('Net balance movement','Positive and negative customer-level movements from October.',graph('movement-chart'))],className='two-grid'),html.Div([card('Sector impact · T+2','Ranked by simulated minus current-rate forecast.',graph('sector-chart')),card('Rate sensitivity','Additional CA average balance; some alternative rates may extrapolate.',graph('sensitivity-chart'))],className='two-grid'),html.Div(className='section-heading',children=[html.H2('Market rates'),html.Span('MOCK · Oct 2026',className='section-tag')]),html.Div([card('CA rate comparison','Illustrative rates, matched to the selected cohort’s SBU mix. Not published bank rates.',graph('market-snapshot')),card('Market rate history',f'Mock OPR: {PEERS.opr_pct.iloc[0]:.2f}% p.a. · Context only; not a model input.',graph('market-trend'))],className='two-grid'),html.Div(className='section-heading',children=[html.H2('Model explainability'),html.Span('MODEL ASSOCIATIONS',className='section-tag')]),html.Div([card('What drives portfolio movement?','T+1 and T+2 cumulative net movement from October at the selected rate. Includes customer reference.',html.Div([html.Div(id='driver-total',className='effect-summary'),graph('portfolio-drivers')])),card('Explore a model effect','Compare unchanged rate, active simulation and adjusted forecast. Change one input; all other initial inputs held fixed.',html.Div([label('Model driver',dcc.Dropdown(id='effect-feature',options=[{'label':v[0],'value':k} for k,v in LEVERS.items()],value='repayment',clearable=False)),html.Div([html.Label('Additional hypothetical change'),html.Strong(id='effect-value')],className='effect-label'),dcc.Slider(-4,4,1,value=0,id='effect-step',marks={-4:'−40%',0:'0%',4:'+40%'},tooltip={'always_visible':False}),html.Div(id='effect-kpis',className='effect-summary'),graph('effect-chart'),html.P(id='effect-note',className='footnote')]))],className='two-grid'),model_specification(),html.Div(id='portfolio-note',className='footnote')]),
        # html.Div(id='customer-page',style={'display':'none'},children=[card('Find a customer','Filter or sort the table, then select a row to view all accounts and loans.',dash_table.DataTable(id='customers',columns=table_columns(COLUMNS),data=[],row_selectable='single',selected_rows=[],filter_action='native',sort_action='native',sort_mode='multi',page_action='native',page_size=9,**table_style())),
        html.Div(id='customer-page',style={'display':'none'},children=[
            card('Find a customer','Filter or sort the table, then select a row to view all accounts and loans.',html.Div([
                forecast_information(),
                dash_table.DataTable(id='customers',columns=table_columns(COLUMNS),data=[],row_selectable='single',selected_rows=[],filter_action='native',sort_action='native',sort_mode='multi',page_action='native',page_size=9,**table_style())
            ])),
            html.Div(id='customer-detail')
        ]),
        html.Footer('Synthetic data only • Net average-balance movement is not gross cash flow • Rate changes are percentage points • Offer held for both months',className='footnote')
    ],className='shell')
])

@app.callback(Output('portfolio-page','style'),Output('customer-page','style'),Input('tabs','value'))
def tabs(value):
    return ({},{'display':'none'}) if value=='portfolio' else ({'display':'none'},{})

def cohort(sbu,sector,band):
    mask=SCORE.ca_rate_pct.between(band[0]-1e-8,band[1]+1e-8)
    if sbu!='All': mask &= SCORE.sbu.eq(sbu)
    if sector!='All': mask &= SCORE.sector.eq(sector)
    return SCORE.loc[mask].copy()

def flows(d,kind,h):
    x=d[f'{kind}_move_t{h}']
    return x.clip(lower=0).sum(), x.clip(upper=0).sum()

@app.callback(Output('delta-label','children'),Output('support','children'),Output('portfolio-kpis','children'),Output('balance-chart','figure'),Output('movement-chart','figure'),Output('sector-chart','figure'),Output('sensitivity-chart','figure'),Output('portfolio-note','children'),Output('customers','data'),Output('customers','selected_rows'),Input('sbu','value'),Input('sector','value'),Input('rate-band','value'),Input('delta','value'))
def update(sbu,sector,band,delta):
    df=cohort(sbu,sector,band); delta=float(delta); title=f'{delta:+.2f}%'
    if df.empty: return title,'No matching customers.',[],blank(),blank(),blank(),blank(),'',[],[]
    d=compare(df,delta,MODEL)
    outside=(~d.scenario_rate_pct.between(MODEL['training_rate_min'],MODEL['training_rate_max'])).sum()
    warn=f'{outside:,} of {len(d):,} customers have simulated rates outside the observed training range; extrapolation.' if outside else ''
    if d.clipped.any(): warn+=f' {d.clipped.sum():,} customer forecasts were floored at RM0.'
    rate=np.average(d.ca_rate_pct,weights=d.ca_avg_balance) if d.ca_avg_balance.sum()>0 else d.ca_rate_pct.mean()
    cards=[kpi('Current CA average balance',money(d.ca_avg_balance.sum()),f'{len(d):,} customers · {d.ca_accounts.sum():,} CA accounts'),kpi('Weighted CA rate',f'{rate:.2f}% → {rate+delta:.2f}%','Current → simulated (p.a.)'),kpi('Additional CA balance · T+2',money(d.lift_t2.sum(),True),'Compared with current-rate forecast'),kpi('Extra interest · 2 months',money(d.cost_t1.sum()+d.cost_t2.sum(),True),'Includes repricing existing CA balances')]
    bal=go.Figure()
    labels=['Oct 2026','Nov · T+1','Dec · T+2']
    for name,color,prefix in [('Current rate',PALE,'baseline'),('Simulated rate',TEAL,'scenario')]:
        values=[d.ca_avg_balance.sum(),d[f'{prefix}_t1'].sum(),d[f'{prefix}_t2'].sum()]
        bal.add_scatter(x=labels,y=values,name=name,mode='lines+markers',line={'color':color,'width':3},hovertemplate='RM %{y:,.0f}<extra>%{fullData.name}</extra>')
    bal.update_yaxes(tickprefix='RM ')
    move=go.Figure()
    for kind,display,color in [('baseline','Current rate',PALE),('scenario','Simulated rate',TEAL)]:
        v=[flows(d,kind,h) for h in [1,2]]
        move.add_bar(x=['T+1 · '+display,'T+2 · '+display],y=[v[0][0],v[1][0]],name=display,marker_color=color,legendgroup=kind,hovertemplate='RM %{y:,.0f}<extra>%{fullData.name}</extra>')
        move.add_bar(x=['T+1 · '+display,'T+2 · '+display],y=[v[0][1],v[1][1]],name=display+' · negative',marker_color=color,legendgroup=kind,showlegend=False,hovertemplate='RM %{y:,.0f}<extra>%{fullData.name}</extra>')
    move.update_layout(barmode='relative',xaxis={'categoryorder':'array','categoryarray':['T+1 · Current rate','T+1 · Simulated rate','T+2 · Current rate','T+2 · Simulated rate']})
    # Distinct offset groups for each policy; positives and negatives remain separate.
    move.update_yaxes(tickprefix='RM ')
    g=d.groupby('sector').lift_t2.sum().sort_values()
    sec=go.Figure(go.Bar(x=g.values,y=g.index,orientation='h',marker_color=[TEAL if x>=0 else RED for x in g],hovertemplate='%{y}<br>RM %{x:,.0f}<extra></extra>'))
    sec.update_xaxes(tickprefix='RM ')
    grid=np.unique(np.round(np.r_[np.arange(DELTA_MIN,DELTA_MAX+.001,.10),0,delta],2))
    base=forecast(df,0,MODEL); curve=go.Figure()
    for h,col in [(1,PALE),(2,TEAL)]:
        vals=[(forecast(df,float(x),MODEL)[f't{h}']-base[f't{h}']).sum() for x in grid]
        curve.add_scatter(x=grid,y=vals,mode='lines+markers',name=f'T+{h}',line={'color':col,'width':3},hovertemplate='%{x:+.2f}%<br>RM %{y:,.0f}<extra>%{fullData.name}</extra>')
    curve.add_vline(x=delta,line_dash='dot',line_color=NAVY); curve.update_xaxes(ticksuffix='%'); curve.update_yaxes(tickprefix='RM ')
    rows=d.sort_values('lift_t2',ascending=False).copy(); rows['id']=rows.cif_key
    cols=[key for _,key,_ in COLUMNS]+['id']
    note=f'Assumptions: latest competitor benchmark, loan repayment, FD balances and activity held constant. Positive/negative movement is the sum of individual CIF changes, not gross inflow/outflow. Baseline means unchanged rate, not zero movement.'
    return title,warn,cards,style_fig(bal),style_fig(move),style_fig(sec),style_fig(curve),note,rows[cols].round(4).to_dict('records'),[0]

@app.callback(Output('market-snapshot','figure'),Output('market-trend','figure'),Output('portfolio-drivers','figure'),Output('driver-total','children'),Input('sbu','value'),Input('sector','value'),Input('rate-band','value'),Input('delta','value'))
def update_insights(sbu,sector,band,delta):
    df=cohort(sbu,sector,band); delta=float(delta)
    if df.empty: return blank(),blank(),blank(),''
    snap=market_snapshot(df,PEERS,delta).sort_values('rate_pct')
    peer=float(snap[snap.label.isin(BANKS)].rate_pct.mean())
    opr=float(PEERS.opr_pct.iloc[0])
    colors={'Our current CA':PALE,'Our simulated CA':TEAL,'Maybank':'#cc9b36','RHB':'#5583b5','Public Bank':'#b66d6c'}
    fig=go.Figure(go.Bar(x=snap.rate_pct,y=snap.label,orientation='h',marker_color=[colors[x] for x in snap.label],text=[f'{v:.2f}%' for v in snap.rate_pct],textposition='outside',cliponaxis=False,hovertemplate='%{y}<br>%{x:.2f}% p.a.<extra></extra>'))
    fig.add_vline(x=peer,line_color=NAVY,line_dash='dot',annotation_text=f'Peer avg {peer:.2f}%',annotation_position='top right')
    fig.update_xaxes(ticksuffix='%',range=[0,max(snap.rate_pct)*1.28])
    fig.update_yaxes(categoryorder='array',categoryarray=snap.label.tolist())
    trend=market_trend(df,MARKET); hist=go.Figure()
    for bank in BANKS:
        b=trend[trend.competitor.eq(bank)].sort_values('snapshot_month')
        hist.add_scatter(x=b.snapshot_month,y=b.weighted,name=bank,mode='lines',line={'color':colors[bank],'width':2},hovertemplate='%{x}<br>%{y:.2f}%<extra>%{fullData.name}</extra>')
    o=MARKET[['snapshot_month','opr_pct']].drop_duplicates().sort_values('snapshot_month')
    hist.add_scatter(x=o.snapshot_month,y=o.opr_pct,name='Mock OPR',mode='lines',line={'color':NAVY,'width':2,'dash':'dash','shape':'hv'},hovertemplate='%{x}<br>%{y:.2f}%<extra>Mock OPR</extra>')
    hist.update_yaxes(ticksuffix='%')
    c=pd.DataFrame({f'T+{h}':pd.Series(portfolio_drivers(df,delta,MODEL,horizon=h)) for h in [1,2]}).fillna(0)
    c=c.loc[c['T+2'].abs().sort_values().index]
    drivers=go.Figure()
    for h,color in [('T+1','#64889b'),('T+2',TEAL)]:
        drivers.add_bar(x=c[h],y=c.index,orientation='h',name=h,marker_color=color,hovertemplate='%{y}<br>RM %{x:+,.0f}<extra>'+h+'</extra>')
    drivers.update_layout(barmode='group',yaxis={'categoryorder':'array','categoryarray':c.index.tolist()})
    drivers.update_xaxes(tickprefix='RM ',zeroline=True,zerolinewidth=2)
    totals=[html.Div([html.Span(f'Predicted T+{h} net movement'),html.Strong(money(c[f'T+{h}'].sum(),True))]) for h in [1,2]]
    totals.append(html.Div('T+2 includes both months; bars reconcile to movement from October. Do not add T+1 and T+2.',className='driver-explanation'))
    return style_fig(fig,300),style_fig(hist,300),style_fig(drivers,390),totals

@app.callback(Output('effect-step','marks'),Output('effect-value','children'),Output('effect-kpis','children'),Output('effect-chart','figure'),Output('effect-note','children'),Input('effect-feature','value'),Input('effect-step','value'),Input('sbu','value'),Input('sector','value'),Input('rate-band','value'),Input('delta','value'))
def update_effect(key,index,sbu,sector,band,delta):
    df=cohort(sbu,sector,band); delta=float(delta); index=int(index or 0)
    marks={i:lever_label(key,lever_value(key,i)) for i in [-4,-2,0,2,4]}
    value=lever_value(key,index); label_text=lever_label(key,value)
    if df.empty: return marks,label_text,[],blank(),''
    curve=effect_curve(df,delta,key,MODEL); selected=curve[curve['index']==index].iloc[0]
    fig=go.Figure()
    for h,color in [(1,'#64889b'),(2,TEAL)]:
        col=f'adjusted_t{h}'
        fig.add_scatter(x=curve.value,y=curve[col],name=f'T+{h} adjusted',mode='lines+markers',line={'color':color,'width':3},connectgaps=False,hovertemplate='Change %{x:+.2f}<br>RM %{y:,.0f}<extra>%{fullData.name}</extra>')
        fig.add_scatter(x=curve.value,y=curve[f'active_t{h}'],name=f'T+{h} active baseline',mode='lines',line={'color':color,'width':1.5,'dash':'dash'},hovertemplate='RM %{y:,.0f}<extra>%{fullData.name}</extra>')
        if not selected.invalid:
            fig.add_scatter(x=[value],y=[selected[col]],mode='markers',marker={'size':12,'color':color,'line':{'color':NAVY,'width':1}},showlegend=False,hoverinfo='skip')
    fig.add_vline(x=value,line_dash='dot',line_color=NAVY)
    fig.update_xaxes(title=LEVERS[key][0]+' change',ticksuffix=' '+LEVERS[key][2]); fig.update_yaxes(tickprefix='RM ',title='Projected CA average balance')
    rows=[('Unchanged-rate baseline','baseline',False),('Active rate scenario (explorer baseline)','active',False),('Adjusted driver forecast','adjusted',False),('Driver impact vs active scenario','',True)]
    def value_for(prefix,h,signed):
        v=selected[f'{prefix}_t{h}'] if prefix else selected[f't{h}']
        return money(v,signed)
    summary=html.Table([
        html.Thead(html.Tr([html.Th('Forecast (RM)'),html.Th('T+1'),html.Th('T+2')])),
        html.Tbody([html.Tr([html.Td(text),html.Td(value_for(prefix,1,signed)),html.Td(value_for(prefix,2,signed))],className='effect-impact' if signed else '') for text,prefix,signed in rows])
    ],className='effect-comparison')
    note='Dashed lines = active scenario before the extra driver change. Driver impact = adjusted forecast minus active scenario; the unchanged-rate baseline is also shown above. The lever does not change the main forecast. Hypothetical changes may be outside observed support and are not causal.'
    if selected.invalid: note='Invalid negative rate: adjusted forecast not scored. '+note
    if key in ['repayment','fd','activity']: note+=' Percentage changes are relative to each customer’s current input; zero remains zero.'
    if key=='own_rate': note+=' This is an extra adjustment on top of the main rate slider.'
    if selected.rate_outside: note+=' Selected forecast includes rates outside the training range.'
    return marks,label_text,summary,style_fig(fig,310),note

@app.callback(Output('customer-detail','children'),Input('customers','derived_virtual_selected_row_ids'),Input('customers','selected_rows'),Input('customers','data'),Input('delta','value'))
def customer_detail(ids,selected,rows,delta):
    if not rows or not selected: return html.Div('Select a customer from the table.',className='notice')
    # selected_rows is positional in the original input data, even after native sorting.
    key=rows[selected[0]]['cif_key'] if selected[0]<len(rows) else None
    if ids is not None and key not in ids: return html.Div('Select a visible customer from the filtered table.',className='notice')
    if key is None: return []
    df=SCORE[SCORE.cif_key==key].copy(); d=compare(df,float(delta),MODEL).iloc[0]
    h=HISTORY[HISTORY.cif_key==key].sort_values('snapshot_month')
    hist=go.Figure()
    for name,color,col in [('CA average',TEAL,'ca_avg_balance'),('FD average',PALE,'fd_avg_balance')]:
        hist.add_scatter(x=h.snapshot_month,y=h[col],name=name,mode='lines',line={'color':color,'width':3},hovertemplate='RM %{y:,.0f}<extra>%{fullData.name}</extra>')
    hist.add_scatter(x=['2026-10','2026-11','2026-12'],y=[d.ca_avg_balance,d.baseline_t1,d.baseline_t2],name='CA current-rate forecast',line={'color':NAVY,'dash':'dot'},mode='lines+markers')
    hist.add_scatter(x=['2026-10','2026-11','2026-12'],y=[d.ca_avg_balance,d.scenario_t1,d.scenario_t2],name='CA simulated forecast',line={'color':TEAL,'dash':'dash'},mode='lines+markers')
    hist.update_yaxes(tickprefix='RM ')
    cont=explain_t1(df,float(delta),MODEL); c=pd.Series(cont).sort_values()
    drivers=go.Figure(go.Bar(x=c.values,y=c.index,orientation='h',marker_color=[TEAL if v>=0 else RED for v in c],hovertemplate='%{y}<br>RM %{x:+,.0f}<extra></extra>')); drivers.update_xaxes(tickprefix='RM ')
    grid=np.unique(np.round(np.r_[np.arange(DELTA_MIN,DELTA_MAX+.001,.05),0,delta],2)); ice=go.Figure(); base=forecast(df,0,MODEL)
    for horizon,color in [(1,PALE),(2,TEAL)]:
        vals=[float(forecast(df,float(x),MODEL)[f't{horizon}'].iloc[0]-base[f't{horizon}'].iloc[0]) for x in grid]
        ice.add_scatter(x=grid,y=vals,mode='lines+markers',name=f'T+{h}',line={'color':color,'width':3})
    ice.add_vline(x=float(delta),line_dash='dot',line_color=NAVY); ice.update_xaxes(ticksuffix='%'); ice.update_yaxes(tickprefix='RM ')
    repay=go.Figure(go.Bar(x=h.snapshot_month,y=h.monthly_loan_repayment,marker_color=NAVY,hovertemplate='RM %{y:,.0f}<extra></extra>')); repay.update_yaxes(tickprefix='RM ')
    ca=CA[CA.cif_key==key].copy(); ca['sim_rate_pct']=ca.rate_pct+float(delta)
    fd=FD[FD.cif_key==key]; ln=LOANS[LOANS.cif_key==key]
    ca_spec=[('Account','account_id','text'),('Product','product','text'),('Avg balance (RM)','avg_balance','numeric'),('Current rate (%)','rate_pct','numeric'),('Simulated rate (%)','sim_rate_pct','numeric')]
    fd_spec=[('Account','account_id','text'),('Avg balance (RM)','avg_balance','numeric'),('Rate (%)','rate_pct','numeric'),('Tenor (months)','tenor_months','numeric')]
    ln_spec=[('Loan','loan_id','text'),('Loan type','loan_type','text'),('Monthly repayment (RM)','monthly_repayment','numeric'),('Outstanding (RM)','outstanding_balance','numeric'),('Rate (%)','rate_pct','numeric')]
    return html.Div([html.Div([html.Div([html.H2(key+' · '+d.customer_name),html.P(f'{d.sbu} / {d.sector} · CA rate {d.ca_rate_pct:.2f}% → {d.scenario_rate_pct:.2f}% · Peer {d.peer_rate_pct:.2f}%',className='subtext')])],className='customer-heading'),html.Div([kpi('CA average balance',money(d.ca_avg_balance),f'{d.ca_accounts} accounts'),kpi('FD average balance',money(d.fd_avg_balance),f'{d.fd_accounts} accounts'),kpi('Monthly loan repayment',money(d.monthly_loan_repayment),f'{d.loan_accounts} loans'),kpi('Additional CA balance · T+2',money(d.lift_t2,True),f'T+1: {money(d.lift_t1,True)}')],className='kpi-grid'),html.Div([card('Balance history & forecast','Monthly averages, not month-end balances.',graph(fig=style_fig(hist,330))),card('Why does the model predict this movement?','T+1 simulated movement: '+money(d.scenario_move_t1,True)+'. Bars sum to the predicted movement.',graph(fig=style_fig(drivers,330)))],className='two-grid'),html.Div([card('Customer rate response (ICE)','Only this customer’s rate changes; other assumptions held fixed.',graph(fig=style_fig(ice))),card('Loan repayment history','Total monthly actual repayments across all loan facilities.',graph(fig=style_fig(repay)))],className='two-grid'),customer_equation(df,float(delta)),card('Current accounts','Account balances reconcile to the CIF; forecasts are at customer level only.',details_table(ca,ca_spec)),html.Div([card('Fixed deposits','FD is context; not repriced.',details_table(fd,fd_spec) if len(fd) else html.P('No FD accounts.',className='subtext')),card('Loan facilities','Loan type and current monthly repayment.',details_table(ln,ln_spec) if len(ln) else html.P('No loan facilities.',className='subtext'))],className='two-grid'),html.P('Driver contributions are relative to training averages, with a customer fixed-effect reference. They explain the model, not causal effects. ICE is a customer-specific what-if curve, not an independently estimated personal elasticity.',className='footnote')],className='customer-detail')

if __name__=='__main__':
    app.run(host='0.0.0.0' if os.getenv('DATABRICKS_APP_PORT') else '127.0.0.1',port=int(os.getenv('DATABRICKS_APP_PORT',os.getenv('PORT','8050'))),debug=False)
