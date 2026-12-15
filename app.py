import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

st.set_page_config(page_title='Road Safety 2025', layout='wide')
st.title('Road Safety Intelligence | 2025')
st.caption('Recorded collisions • Department for Transport • Exploratory analysis')

# 1. Load and preprocess the original dataset
@st.cache_data
def load_data():
    path = Path(__file__).parent / 'dft-road-casualty-statistics-collision-2025.csv'
    raw = pd.read_csv(path, low_memory=False)
    df = raw.drop_duplicates().copy()
    df['Date'] = pd.to_datetime(df['date'], format='%d/%m/%Y', errors='coerce')
    df['Month'] = df['Date'].dt.month
    df['Day'] = df['Date'].dt.day_name()
    df['Hour'] = pd.to_datetime(df['time'], format='%H:%M', errors='coerce').dt.hour
    df['Severity'] = df['collision_severity'].map({1:'Fatal', 2:'Serious', 3:'Slight'}).fillna('Unknown')
    df['Area'] = df['urban_or_rural_area'].map({1:'Urban', 2:'Rural', 3:'Unclassified'}).fillna('Unknown')
    df['Severe'] = df['collision_severity'].isin([1, 2])
    df['Known severity'] = df['collision_severity'].isin([1, 2, 3])
    # Preserve original codes; do not guess meanings of undocumented categories.
    for source, label in [('road_type','Road type'), ('weather_conditions','Weather'),
                          ('light_conditions','Light'), ('road_surface_conditions','Surface'),
                          ('police_force','Police force')]:
        df[label] = df[source].astype(str).replace('-1', 'Unavailable (-1)')
    return raw, df

try:
    raw, df = load_data()
except FileNotFoundError:
    st.error('Place the original CSV beside app.py.')
    st.stop()

# 2. Global filters
st.sidebar.header('Explore collisions')
months = st.sidebar.slider('Month range', 1, 12, (1, 12))
areas = st.sidebar.multiselect('Area', sorted(df.Area.unique()), default=sorted(df.Area.unique()))
severities = st.sidebar.multiselect('Severity', sorted(df.Severity.unique()), default=sorted(df.Severity.unique()))
speeds = sorted(df.speed_limit.dropna().unique())
speed = st.sidebar.multiselect('Speed limit (mph)', speeds, default=speeds)
d = df[df.Month.between(*months) & df.Area.isin(areas) &
       df.Severity.isin(severities) & df.speed_limit.isin(speed)].copy()
if d.empty:
    st.warning('No records match these filters. Change your selections.')
    st.stop()

# 3. Reusable chart and summary functions
colors = {'Fatal':'#b91c1c', 'Serious':'#d97706', 'Slight':'#2563eb', 'Unknown':'#64748b'}
def show(fig):
    fig.update_layout(margin=dict(l=15,r=15,t=55,b=15))
    st.plotly_chart(fig, use_container_width=True)

def counts(column):
    return d.groupby(column).size().reset_index(name='Collisions')

def severe_share(data):
    known = data[data['Known severity']]
    return 100 * known['Severe'].mean() if len(known) else float('nan')

# 4. KPI cards
k = st.columns(5)
k[0].metric('Collisions', f'{len(d):,}')
k[1].metric('Casualties', f'{d.number_of_casualties.sum():,}')
k[2].metric('Vehicles involved', f'{d.number_of_vehicles.sum():,}')
k[3].metric('Fatal collisions', f'{(d.Severity == "Fatal").sum():,}')
k[4].metric('Fatal or serious share', f'{severe_share(d):.2f}%')
st.caption('All charts reflect selected records. Severity filters change the denominator of severity shares.')

overview, time, roads, impact, geo, sensitivity, quality = st.tabs([
    'Overview', 'Time patterns', 'Road & environment', 'Impact', 'Geography', 'Sensitivity', 'Data quality'])

# 5. Overview
with overview:
    a,b = st.columns(2)
    with a:
        show(px.pie(counts('Severity'), names='Severity', values='Collisions',
                    color='Severity', color_discrete_map=colors, title='Collision severity'))
    with b:
        show(px.pie(counts('Area'), names='Area', values='Collisions', hole=.55,
                    title='Urban and rural distribution'))
    show(px.bar(counts('speed_limit'), x='speed_limit', y='Collisions',
                labels={'speed_limit':'Speed limit (mph)'}, title='Collisions by speed limit'))

# 6. Time patterns
with time:
    monthly = counts('Month').set_index('Month').reindex(range(months[0], months[1]+1), fill_value=0).reset_index()
    monthly['Daily average'] = monthly.Collisions / pd.to_datetime(monthly.Month.astype(str)+'-2025', format='%m-%Y').dt.days_in_month
    show(px.line(monthly, x='Month', y='Collisions', markers=True, title='Monthly collision counts'))
    show(px.line(monthly, x='Month', y='Daily average', markers=True, title='Average daily collisions by month'))
    show(px.bar(counts('Hour'), x='Hour', y='Collisions', title='Hourly collision counts'))
    days = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
    heat = pd.crosstab(d.Day, d.Hour).reindex(index=days, columns=range(24), fill_value=0)
    show(px.imshow(heat, aspect='auto', color_continuous_scale='Blues', title='Day and hour heatmap',
                   labels={'x':'Hour','y':'Day','color':'Collisions'}))

# 7. Road and environmental patterns
with roads:
    factor = st.selectbox('Compare severity across', ['Weather','Light','Surface','Road type','speed_limit','Area'])
    grouped = d.groupby([factor,'Severity']).size().reset_index(name='Collisions')
    show(px.bar(grouped, x=factor, y='Collisions', color='Severity', barmode='group',
                color_discrete_map=colors, title='Collision counts by condition and severity'))
    known = d[d['Known severity']]
    rates = known.groupby(factor).Severe.agg(['mean','size']).reset_index()
    rates['Percent'] = rates['mean'] * 100
    show(px.bar(rates, x=factor, y='Percent', hover_data=['size'], title='Fatal or serious share among recorded collisions'))
    st.caption('Small groups may produce unstable percentages. Condition labels are original codes pending codebook verification.')
    tree = d.groupby(['Area','Road type']).size().reset_index(name='Collisions')
    show(px.treemap(tree, path=['Area','Road type'], values='Collisions', title='Road type hierarchy'))
    sun = d.groupby(['Area','Road type','Severity']).size().reset_index(name='Collisions')
    show(px.sunburst(sun, path=['Area','Road type','Severity'], values='Collisions', title='Area, road type and severity'))

# 8. Collision impact
with impact:
    show(px.histogram(d, x='number_of_casualties', log_y=True, title='Casualties per collision (log count axis)'))
    pairs = d.groupby(['number_of_vehicles','number_of_casualties']).size().reset_index(name='Collisions')
    show(px.scatter(pairs, x='number_of_vehicles', y='number_of_casualties', size='Collisions',
                    title='Vehicles and casualties (bubble size = collision count)'))
    show(px.box(d, x='Severity', y='number_of_casualties', color='Severity',
                color_discrete_map=colors, points=False, title='Casualties by severity'))
    st.write('Pearson correlation:', round(d.number_of_vehicles.corr(d.number_of_casualties), 3))

# 9. Geography
with geo:
    located = d.dropna(subset=['latitude','longitude'])
    if len(located):
        show(px.density_map(located, lat='latitude', lon='longitude', radius=12,
                            center=dict(lat=54, lon=-2), zoom=4, map_style='carto-positron',
                            title='Recorded collision density'))
    st.caption(f'{len(d)-len(located):,} selected records lack coordinates. Map shows counts, not risk per journey.')
    top = counts('Police force').nlargest(10,'Collisions').sort_values('Collisions')
    show(px.bar(top, x='Collisions', y='Police force', orientation='h', title='Ten police force codes with most records'))

# 10. Sensitivity analysis: compare original and alternative assumptions
with sensitivity:
    st.subheader('Do extreme casualty counts affect conclusions?')
    cutoff = st.number_input('Alternative maximum casualties per collision', min_value=1, max_value=200, value=10)
    alternative = d[d.number_of_casualties <= cutoff]
    comparison = pd.DataFrame({'Scenario':['All selected records','Alternative cutoff'],
        'Records':[len(d),len(alternative)],
        'Mean casualties':[d.number_of_casualties.mean(),alternative.number_of_casualties.mean()],
        'Severe share (%)':[severe_share(d),severe_share(alternative)]})
    st.dataframe(comparison, hide_index=True)
    show(px.bar(comparison, x='Scenario', y='Mean casualties', title='Sensitivity of mean casualties'))
    st.caption('Alternative exclusion is a test only, not a claim that extreme records are invalid.')
    st.write(f'Records excluded in alternative: {len(d)-len(alternative):,}')

# 11. Data quality and transparency
with quality:
    st.write(f'Original records: {len(raw):,} | Exact duplicates: {raw.duplicated().sum():,}')
    audit = pd.DataFrame({'Null cells':raw.isna().sum(),
                          'Minus-one codes':raw.astype(str).eq('-1').sum()})
    st.dataframe(audit, use_container_width=True)
    st.write('Unparsed dates:', int(df.Date.isna().sum()), '| Unparsed times:', int(df.Hour.isna().sum()))
    st.write('Preprocessing: exact duplicates removed; dates and times parsed; selected codes labelled; missing coordinates excluded only from maps.')
    st.write('Limitations: one year, no traffic exposure, no actual vehicle speed; associations do not establish causation.')
    st.dataframe(d.head(200))
    st.download_button('Download filtered data', d.to_csv(index=False), 'filtered_collisions.csv', 'text/csv')
