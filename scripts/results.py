# python
# -*- coding: utf-8 -*-
from compile.dataframe import *
from compile.compile import *
from compile.stats import *
from compile.visualization import *

outdir = 'results/compilation/'
datasets = ['vhh', 'fls', 'fls10']
approaches = ['aafeat', 'embed', 'ftune']
#===================================================
# STEP 1a: Save raw results into CSV
# STEP 1b: Save raw results for combined FLS datasets - side by side
# STEP 1c: Save raw results for combined FLS datasets - side by side
# STEP 1d: Save raw results on LoRA params into CSV
#===================================================
# save the csv (run only once)
def save_csv(outdir):
	for dat in datasets:
		for approach in approaches:
			# Step 1a
			# version 1: per dataset and approach (train+optim) (raw data used for downstream analyses)
			df = compile_results(dat, approach, outdir, save=True)

			# version 2: per dataset and approach with stats 
			# stats and performance improvement (optim vs. default), (across subs)
			df2 = compile_results_stats(df, outdir, save=True)

	# Step 1b (FLS dataset)
	compile_fls_subsets(outdir, save=True)
	# =AND(D3>E3, E3>F3) (manually create a new column and formula)

	# Step 1c (Embed side by side)
	compile_embed_subsets(outdir, save=True)


	# Step 1d (LoRA params)
	# save the csv for lora params (run only once)
	all_df = get_lora_params('all', outdir, True)
	best_df = get_lora_params('best', outdir, True)


#! RUN (ONCE TO SAVE FILES)
#save_csv(outdir)

#===================================================
# STEP 2: Get reference dataset for further use (run each time to load dataset)
#===================================================
# load all datasets for downstream analyses
def load_datasets():
	names = []
	dfs = []
	for dat in datasets:
		for approach in approaches:
			# version 1: per dataset and approach (train+optim)
			df = compile_results(dat, approach, outdir, save=False)
			dfs.append(df)
			names.append(f'{dat}_{approach}')

	dfs_dict = dict(zip(names, dfs))
	return (dfs_dict)

#! RUN
dfs = load_datasets()

# For Approach analysis
# for following analyses, use this dataset
# e.g. to get fls aafeat, dfs['fls_aafeat']

# for LoRA analysis
#all_df = get_lora_params('all', outdir, save=False)
#best_df = get_lora_params('best', outdir, save=False)

#print(dfs['vhh_aafeat'].head(2))

#===================================================
# STEP 3: Check maximum values
#===================================================

def get_maxval(approach):
	for dset in datasets:
		#df = dfs[f'{dset}_{approach}'][dfs[f'{dset}_{approach}']['mode'] == 'optim'].sort_values('mean', ascending=False)
		# to compare between esm models
		df = dfs[f'{dset}_{approach}'][dfs[f'{dset}_{approach}']['mode'] == 'optim']
		df = df[df['sub']=='max']
		max_list = ['ESM2-3B', 'ESM1v-Ensemble', 'ESM1v-1', 'ESM2-650M', 'ESM2-150M', 'ESM2-35M', 'ESM2-8M']
		df = df[df['feature'].isin(max_list)].sort_values('mean', ascending=False)
		print(df)
		#print(df.head(5)['feature'].values.tolist())

#get_maxval('embed')

#===================================================
# STEP 4: Get visualization plots
#===================================================
#AAFEAT = [dfs[f'{dat}_aafeat'] for dat in datasets]
#Figure2 = get_line_plot(AAFEAT, f'{outdir}/figures/Figure2_raw.pdf', 15, 12, save=True)
#EMBED = [dfs[f'{dat}_embed'] for dat in datasets]
#Figure3 = get_line_plot(EMBED, f'{outdir}/figures/Figure3_raw.pdf', 15, 12, save=True)
#FTUNE = [dfs[f'{dat}_ftune'] for dat in datasets]
#Figure4 = get_dot_plotv2(FTUNE, f'{outdir}/figures/Figure4_raw3.pdf', 15, 12, save=False)
#Figure5 = get_diff_plot(FTUNE, f'{outdir}/figures/Figure4X_raw.pdf', 15, 9, save=True)
#Figure6 = get_lora_plot_all(all_df, f'{outdir}/figures/Figure5_lora_all_raw3.pdf', 15, 15, save=True)
#Figure7 = get_top_plotA(dfs, 'optim', f'{outdir}/figures/Figure6_topA_raw.pdf', 15, 9, save=True)
#Figure8 = get_top_plotB(dfs, 'optim', f'{outdir}/figures/Figure6_topB_raw.pdf', 15, 10, save=True)
#Figure9 = get_pareto_plot(dfs, 'optim',f'{outdir}/figures/Figure7_Paretto_rawnolabel2.pdf', 12, 7, save=True) #12,7
#FigureS1 #existing
#FigureS1 = get_scaled_unscaled_plm(f'{outdir}/figures/FigureS1_embed_scaled_raw.pdf', 12, 7, save=True)
#FigureS2 #existing		
#FigureS3 #existing
#FigureS4 = get_lora_plot_best(best_df, f'{outdir}/figures/FigureS4_lora_best_rawnolabel1.pdf', 15, 7, save=True)	
#FigureS5 = get_lora_plot_model(best_df, f'{outdir}/figures/FigureS5_lora_bestmodellabel_raw.pdf', 14, 8.5, save=True)
#FigureS6 = get_sorted_plot2(dfs, 'mean', f'{outdir}/figures/FigureS6_sortedscore_raw.pdf', 12, 7, save=True)
#FigureS7 = get_sorted_plot2(dfs, 'time', f'{outdir}/figures/FigureS7_sortedtime_raw.pdf', 12, 7, save=True)

#FigureS6 = get_sorted_plot2(dfs, 'mean', f'{outdir}/figures/FigureS6_sortedscoreoptim_raw.pdf', 12, 7, save=True)
#FigureS7 = get_sorted_plot2(dfs, 'time', f'{outdir}/figures/FigureS7_sortedtimeoptim_raw.pdf', 12, 7, save=True)

"""
dat='vhh'
dfa = pd.concat([dfs[f'{dat}_aafeat'], dfs[f'{dat}_embed'], dfs[f'{dat}_ftune']])
comb = []
for mod in ['default','optim']:
	df = dfa[dfa['mode'] == mod]
	df = df.drop_duplicates()
	df = df[['approach','feature','sub','mean','std','meantime']]
	df.columns = ['approach','feature','sub',f'{mod}mean',f'{mod}std',f'{mod}time']
	df[f'{mod}time'] = np.log(df[f'{mod}time'])
	df[f'{mod}effadj'] = df[f'{mod}mean'] / df[f'{mod}time']
	comb.append(df)
comb_df = pd.merge(comb[0], comb[1], on=['approach','feature', 'sub'], how='outer')
print(comb_df.columns)
"""	
def compile_main_figures():
	# Main Figures
	AAFEAT = [dfs[f'{dat}_aafeat'] for dat in datasets]
	Figure2 = get_line_plot(AAFEAT, f'{outdir}/figures/Figure2_aafeatxx.pdf', 15, 12, save=True)

	#EMBED = [dfs[f'{dat}_embed'] for dat in datasets]
	Figure3 = get_line_plot(EMBED, f'{outdir}/figures/Figure3_embed.pdf', 15, 12, save=True)

	#FTUNE = [dfs[f'{dat}_ftune'] for dat in datasets]
	Figure4 = get_bar_plot(FTUNE, f'{outdir}/figures/Figure4_ftune.pdf', 15, 10, save=True)

	Figure5 = get_lora_plot_all(all_df, f'{outdir}/figures/Figure5_lora_all.pdf', 10, 9, save=True)

	Figure6 = get_top_plot(dfs, 'optim', f'{outdir}/figures/Figure6_top.pdf', 15, 14, save=True)

	Figure7 = get_pareto_plot(dfs, 'optim',f'{outdir}/figures/Figure7_Paretto.pdf', 12, 7, save=True)

def compile_supp_figures():
	FigureS1 = get_scaled_unscaled_plm(f'{outdir}/figures/FigureS1_embed_scaled.pdf', 12, 7, save=True) #(scaled)
	FigureS2 = get_embedtoken_plot(f'{outdir}/figures/FigureS2_embed_token.pdf', 12, 7, save=True)

	FigureS4 = get_lora_plot_best(best_df, f'{outdir}/figures/FigureS4_lora_best.pdf', 16, 7, save=True)
	FigureS5 = get_lora_plot_model(best_df, f'{outdir}/figures/FigureS5_lora_bestmodel.pdf', 14, 8.5, save=True)
	FigureS6 = get_sorted_plot2(dfs, 'mean', f'{outdir}/figures/FigureS6_score.pdf', 12, 7, save=True)
	FigureS7 = get_sorted_plot2(dfs, 'time', f'{outdir}/figures/FigureS7_time.pdf', 12, 7, save=True)


	#Figure9=get_pareto_plot(dfs, f'{outdir}/figures/FigureS9_paretto.pdf', 12, 7, save=False)

#===================================================
# STEP 5: Get statistics
#===================================================

# (A) Statistics for pairwise comparison
# i) between optim and default
# ii) between two subs
#compile_pairwise_statistics(dfs, outdir, save=True)
#comp_df = compile_pairwise_statistics(dfs, outdir, save=False)
#comp_df = test_stats(dfs, 'vhh')
#print(comp_df.iloc[0])
#print(comp_df.columns)
# Index(['dataset', 'mode', 'comp1', 'comp2', 'pval', 'min', 'minfeat', 'max',
#       'maxfeat', 'better'],


# (B) Statistics to compare between model size and performance (embed and ftune)
# for sl-embed and ft
compile_dimension_statistics(dfs, outdir, save=True)

# or manually

# (a) Statistics (p-val and perf) between two items (manually)
#pnote = compare_two_modes(dfs['vhh_aafeat'], 'mode', 'optim', 'default', sub=None)
#print(pnote)

# b) Statistics for a single model
#for dset in datasets:
#	note1 = get_size_vs_performance(dfs, dset, 'embed', 'max', esm=None)
#	note2 = get_size_vs_performance(dfs, dset, 'embed', 'max', esm='yes')
#	print(note1)
#	print(note2)



# LoRA params (all not significant)
#print(best_df.head())
#lst = ['r', 'a', 'm', 'scaling', 'percent', 'perf_per_param']
#for dat in ['vhh', 'fls', 'fls10']:
#	df = best_df[best_df['dset']==dat]
#	for l in lst:
#		rho, p = spearmanr(df[l], df['score'])
#		print(l, dat, round(rho, 3), p)
		


# Additional analysis: compare  results between optuna and default, view with boxplot, and get statistics
# (i) all features
"""
width=15
height=8

clr_maps = {'aafeat':'forestgreen','embed_mean':'red', 'embed_max':'magenta', 'embed_sum':'darkorchid', 'ftune_lora':'blue', 'ftune_full':'cyan'}

fig, ax = plt.subplots(2, 7, figsize=(width,height), layout='constrained')
sns.set(style="whitegrid")
for xd, dat in enumerate(['fls', 'vhh']):
	dfa = pd.concat([dfs[f'{dat}_aafeat'], dfs[f'{dat}_embed'], dfs[f'{dat}_ftune']])
	comb = []
	for mod in ['train','optim']:
		df = dfa[dfa['mode'] == mod]
		df = df.drop_duplicates()
		df = df[['approach','feature','sub','mean']] #,'std','meantime']]
		df.columns = ['approach','feature','sub',f'{mod}mean'] #,f'{mod}std',f'{mod}time', 'feat']
		#df[f'{mod}time'] = np.log(df[f'{mod}time'])
		#df[f'{mod}effadj'] = df[f'{mod}mean'] / df[f'{mod}time']
		comb.append(df)
	comb_df = pd.merge(comb[0], comb[1], on=['approach','feature', 'sub'], how='outer')
	comb_df['feat'] = comb_df['approach'] + '_' + comb_df['sub']
	comb_df.loc[comb_df['feat'].str.contains('aafeat', case=False, na=False), 'feat'] = 'aafeat'

	comb_df.columns = ['approach', 'feature', 'sub', 'Default', 'Optimized', 'feat']
	#print(comb_df.head())
	sns.boxplot(data=comb_df[['Default', 'Optimized']], palette=['gray', 'black'], ax=ax[xd][0])
	stat1, pval1 = stats.ttest_rel(comb_df['Default'], comb_df['Optimized'])
	y1 = max(comb_df['Default'].max(), comb_df['Optimized'].max())
	ax[xd][0].text(1, y1, (get_sig(pval1, 2)).split("(")[-1].strip(")"), ha='center', va='bottom', fontsize=12)

	#for idx, sub in enumerate(['aafeat', 'embed', 'ftune']):
	#feats = comb_df['feat'].unique().tolist()
	feats = ['aafeat', 'embed_max', 'embed_mean', 'embed_sum', 'ftune_full', 'ftune_lora']
	for idx, sub in enumerate(feats):
		#df = comb_df[comb_df['approach']==sub]
		df = comb_df[comb_df['feat']==sub]
		sns.boxplot(data=df[['Default', 'Optimized']], palette=['gray', clr_maps[sub]], ax=ax[xd][idx+1]).set(title=f'{dat.upper()} / {sub}')

		stat, pval = stats.ttest_rel(df['Default'], df['Optimized'])

		# Determine vertical position (just above the top whisker)
		y = max(df['Default'].max(), df['Optimized'].max())  # adjust offset
		# Place the annotation on top of the second box
		ax[xd][idx+1].text(1, y, (get_sig(pval, 2)).split("(")[-1].strip(")"), ha='center', va='bottom', fontsize=12)

#plt.show()
#plt.savefig(f'{outdir}/figures/FigureS8_hpo2.pdf', 
plt.savefig(f'{outdir}/figures/FigureS8_hpo3.pdf', bbox_inches='tight', transparent=True, pad_inches=0)
# (ii) per approach
"""
