import pandas as pd
import numpy as np
from scipy.special import comb
from itertools import combinations
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, GroupKFold, StratifiedKFold, TimeSeriesSplit, BaseCrossValidator
import gc

def plot_combpurgecv_indices(split_indices, cv, df, lw=10, conf_string=''):
    """Create a sample plot for indices of a cross-validation object."""
    _, ax = plt.subplots()
    n_combs = len(split_indices) # cv.test_comb_list
    cmap_cv = plt.cm.coolwarm    
    # Generate the training/testing visualizations for each CV split
    for ii, (train_idx, valid_idx, embargo_idx) in enumerate(split_indices):
        # Fill in indices with the training/test groups
        indices = np.array([np.nan] * len(df))
        #print(train_idx, valid_idx,embargo_idx)
        indices[valid_idx] = 1
        indices[train_idx] = 0
        indices[embargo_idx] = 0.5
        ax.scatter(
            range(len(indices)),
            [ii + 0.5] * len(indices),
            c=indices,
            marker="_",
            lw=lw,
            cmap=cmap_cv,
            vmin=-0.2,
            vmax=1.2,
        )        
    yticklabels = list(range(n_combs))
    ax.set(
        yticks=np.arange(n_combs) + 0.5,
        yticklabels=yticklabels,
        xlabel="Sample index",
        ylabel="CV iteration",
        ylim=[n_combs, -0.2],
###        xlim=[0, len(train_idx) + len(valid_idx) + len(embargo_idx)],
    )
    ax.set_title("{}".format(type(cv).__name__), fontsize=15)
    plt.savefig('cpcv_%s_%s.png'%(type(cv).__name__, conf_string))
    plt.close()

def plot_cv_indices(split_indices, cv, df, lw=10, conf_string=''):
    """Create a sample plot for indices of a cross-validation object."""
    _, ax = plt.subplots()
    n_combs = len(split_indices) # cv.test_comb_list
    cmap_cv = plt.cm.coolwarm    
    # Generate the training/testing visualizations for each CV split
    for ii, (train_idx, valid_idx) in enumerate(split_indices):
        # Fill in indices with the training/test groups
        indices = np.array([np.nan] * len(df))
        indices[valid_idx] = 1
        indices[train_idx] = 0
        ax.scatter(
            range(len(indices)),
            [ii + 0.5] * len(indices),
            c=indices,
            marker="_",
            lw=lw,
            cmap=cmap_cv,
            vmin=-0.2,
            vmax=1.2,
        )        
    yticklabels = list(range(n_combs))
    ax.set(
        yticks=np.arange(n_combs) + 0.5,
        yticklabels=yticklabels,
        xlabel="Sample index",
        ylabel="CV iteration",
        ylim=[n_combs, -0.2],
        xlim=[0, max(np.max(train_idx), np.max(valid_idx))],
    )
    ax.set_title("{}".format(type(cv).__name__), fontsize=15)
    plt.savefig('cv_%s_%s.png'%(type(cv).__name__, conf_string))
    plt.close()


class CombinatorialPurgedGroupKFold():
    def __init__(self, n_splits = 6, n_test_splits = 2, purge = 1, pctEmbargo = 0.01, **kwargs):
        self.n_splits = n_splits
        self.n_test_splits = n_test_splits
        self.purge = purge
        self.pctEmbargo = pctEmbargo
        
    def split(self, X, y = None, groups = None):
        if groups is None:
            raise ValueError(
                "The 'groups' parameter should not be None")
            
        u, ind = np.unique(groups, return_index = True)
        unique_groups = u[np.argsort(ind)]
        n_groups = len(unique_groups)
        group_dict = {g:list(groups[groups == g].index) for g in groups.unique()}
                
        n_folds = comb(self.n_splits, self.n_test_splits, exact = True)
        if n_folds > n_groups:
            raise ValueError(
                ("Cannot have number of folds={0} greater than"
                 " the number of groups={1}").format(n_folds,
                                                     n_groups))
            
        mbrg = int(n_groups * self.pctEmbargo)
        if mbrg < 0:
            raise ValueError(
                "The number of 'embargoed' groups should not be negative")
        
        split_dict = {}
        group_test_size = n_groups // self.n_splits        
        for test_splits in combinations(range(self.n_splits), self.n_test_splits):
            test_groups = []
            banned_groups = []
            for (split_idx, split) in enumerate(test_splits):
                if split == 0:
                    left_limit = 0
                    right_limit = int((split + 1) * group_test_size)
                    left_embargo = 0
                    right_embargo = 0 if (split_idx < len(test_splits) - 1 and test_splits[split_idx + 1] == (split + 1)) else self.purge + mbrg
                elif split == self.n_splits - 1:
                    left_limit = int(split * group_test_size)
                    right_limit = n_groups
                    left_embargo = 0 if (split_idx > 0 and test_splits[split_idx - 1] == (split - 1)) else self.purge
                    right_embargo = 0
                else:
                    left_limit = int(split * group_test_size)
                    right_limit = int((split + 1) * group_test_size)
                    left_embargo = 0 if (split_idx > 0 and test_splits[split_idx - 1] == (split - 1)) else self.purge
                    right_embargo = 0 if (split_idx < len(test_splits) - 1 and test_splits[split_idx + 1] == (split + 1)) else self.purge + mbrg
                test_groups += list(unique_groups[left_limit + left_embargo:right_limit - right_embargo])
                if left_embargo > 0:
                    banned_groups += list(unique_groups[left_limit:left_limit + left_embargo])
                if right_embargo > 0:
                    banned_groups += list(unique_groups[right_limit - right_embargo:right_limit])
            train_groups = [i for i in unique_groups if (i not in banned_groups) and (i not in test_groups)] 
            train_idx = []
            test_idx = []
            embargo_idx = []
            for train_group in train_groups:
                train_idx += group_dict[train_group]
            for test_group in test_groups:
                test_idx += group_dict[test_group]
            for banned_group in banned_groups:
                embargo_idx += group_dict[banned_group]
            train_idx_set = set(train_idx)
            print('%d train, %d val, %d embargo'%(len(train_idx), len(test_idx), len(embargo_idx)))
            assert (len(train_idx_set.intersection(test_idx)) == 0)
            assert (len(train_idx_set.intersection(embargo_idx)) == 0)
            assert (len(set(test_idx).intersection(embargo_idx)) == 0)
            assert len(set(train_idx + embargo_idx + test_idx)) == len(X)
            yield train_idx, test_idx, embargo_idx


class PurgedGroupTimeSeriesSplit(BaseCrossValidator):
    """
    Time series "walk forward" split allowing grouping on a specified column (e.g. 'date') and embargo between train and val sets.
    We can pick either most recent folds (given stride == test_set_size), or evenly spread folds given the length of the available dataset.
    Parameters
    ----------
    n_splits : int
        Number of cross-validation splits.
    train_set_size : int
        Number of unique group values (e.g., dates) to include in the training set.
    test_set_size : int
        Number of unique group values (e.g., dates) to include in the test set.
    embargo_size : int
        Number of group values to embargo between train and test sets.
    recent_or_spread_folds : str
        Strategy to select folds: 'recent' (most recent possible disjoint folds) or 'spread' (evenly distributed).
    """
    def __init__(self, n_splits, train_set_size, test_set_size, embargo_size=0, recent_or_spread_folds='recent'):
        if recent_or_spread_folds not in ['recent', 'spread']:
            raise ValueError("recent_or_spread_folds must be 'recent' or 'spread'")
        self.train_set_size = train_set_size
        self.test_set_size = test_set_size
        self.embargo_size = embargo_size
        self.n_splits = n_splits
        self.recent_or_spread_folds = recent_or_spread_folds
        
    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits
        
    def split(self, X, y=None, groups=None):
        if groups is None:
            raise ValueError("The 'groups' parameter must be provided, e.g. df['date']")
            
        unique_groups = pd.Series(groups).drop_duplicates().reset_index(drop=True)
        n_unique_groups = len(unique_groups)
        stride = self.test_set_size
        total_window = self.train_set_size + self.embargo_size + self.test_set_size
        max_possible_folds = (n_unique_groups - total_window) // stride + 1
        
        if max_possible_folds < self.n_splits:
            suggest_total_window = n_unique_groups - (self.n_splits - 1) * stride
            suggest_train_set_size = suggest_total_window - self.test_set_size - self.embargo_size
            raise ValueError(f"Too many folds requested. Maximum possible for given parameters is {max_possible_folds} (n_unique_groups={n_unique_groups}, total_window={total_window}, stride={stride}). Suggestion: max_train_group_size={suggest_train_set_size}")
        
        if self.recent_or_spread_folds == 'recent':
            start_indices = list(range(n_unique_groups - total_window - (self.n_splits - 1) * stride, n_unique_groups - total_window + 1, stride))
        else:  # spread
            max_start = n_unique_groups - total_window
            start_indices = [int(round(i)) for i in np.linspace(0, max_start, self.n_splits)]
        assert start_indices[0] >= 0
            
###        group_to_indices = pd.Series(index=range(len(groups)), data=groups).groupby(groups).groups
        group_to_indices = groups.groupby(groups).groups
        
###        print('group_to_indices = ', group_to_indices)
        
        for i, fold_start in enumerate(start_indices):
            train_start = fold_start
            train_end = train_start + self.train_set_size
            embargo_start = train_end
            embargo_end = embargo_start + self.embargo_size
            test_start = embargo_end
            test_end = test_start + self.test_set_size
            
            if test_end > n_unique_groups:
                continue
                
            train_groups = unique_groups[train_start:train_end]
            embargo_groups = unique_groups[embargo_start:embargo_end] if self.embargo_size > 0 else []
            test_groups = unique_groups[test_start:test_end]
            unused_groups = pd.concat([unique_groups[:train_start], unique_groups[test_end:]])
            
###            print('test_groups = ', test_groups)
            
            train_indices = np.array([idx for grp in train_groups for idx in group_to_indices[grp]], dtype=np.int64)
            embargo_indices = np.array([idx for grp in embargo_groups for idx in group_to_indices.get(grp, [])], dtype=np.int64)
            test_indices = np.array([idx for grp in test_groups for idx in group_to_indices[grp]], dtype=np.int64)
            unused_indices = np.array([idx for grp in unused_groups for idx in group_to_indices[grp]], dtype=np.int64)
            
            print('fold %d, %d train (%d - %d), %d val (%d - %d), %d embargo (%d - %d), %d unused'%(i, len(train_indices), min(train_indices), max(train_indices),
                                                                                                              len(test_indices), min(test_indices), max(test_indices),
                                                                                                              len(embargo_indices), min(embargo_indices) if len(embargo_indices) > 0 else -1, max(embargo_indices) if len(embargo_indices) > 0 else -1,
                                                                                                              len(unused_indices)))
            assert(len(train_indices) > 0)
            assert(len(test_indices) > 0)
            assert (len(np.intersect1d(train_indices, test_indices, assume_unique=True)) == 0)
            assert (len(np.intersect1d(test_indices, embargo_indices, assume_unique=True)) == 0)
            assert (len(np.intersect1d(train_indices, embargo_indices, assume_unique=True)) == 0)
            assert (len(np.intersect1d(train_indices, unused_indices, assume_unique=True)) == 0)
            assert (len(np.intersect1d(test_indices, unused_indices, assume_unique=True)) == 0)
            assert (len(np.intersect1d(embargo_indices, unused_indices, assume_unique=True)) == 0)
            if (len(np.union1d(np.union1d(np.union1d(train_indices, test_indices), embargo_indices), unused_indices)) != len(X)):
                print('used = %d, total = %d'%(len(np.union1d(np.union1d(np.union1d(train_indices, test_indices), embargo_indices), unused_indices)), len(X)))
                assert(False)
            
            yield train_indices, test_indices, embargo_indices

def get_cv_indices(df, cv_method, folds = 5, folds_head = -1,
        cpcv_test_groups = 1, embargo_train_test = 0,
        max_train_group_size = -1, max_valid_group_size = -1, max_test_group_size = -1,
        ensemble_nested_folds = 5,
        kfold_shuffle = False, seed = None,
        time_column = 'date', group_by_column = 'ticker', do_plots=False):
    if cv_method == 'kfold':
        print('KFold(', folds, kfold_shuffle, seed, ')')
        cv = KFold(folds, shuffle=kfold_shuffle, random_state = seed if kfold_shuffle else None)
        split_indices = [(train_idx, valid_idx) for (train_idx, valid_idx) in cv.split(df)]
    elif cv_method in ['group_kfold', 'group_kfold_time']:
        print('GroupKFold(', cv_method, folds, ')')
        cv = GroupKFold(folds)
        split_indices = [(train_idx, valid_idx) for (train_idx, valid_idx) in cv.split(df, groups = df[group_by_column if cv_method == 'group_kfold' else time_column])]
    elif cv_method == 'stratified_kfold':
        assert config.stratify_on is not None
        cv = StratifiedKFold(config.folds, shuffle=config.kfold_shuffle, random_state = config.seed)
        split_indices = [(train_idx, valid_idx) for (train_idx, valid_idx) in cv.split(df, df[config.stratify_on])]
    elif cv_method == 'ts':
        print('TimeSeriesSplit(', folds, max_train_group_size, max_test_group_size, embargo_train_test, ')')
        cv = TimeSeriesSplit(folds,
                            max_train_size=max_train_group_size if max_train_group_size > 0 else None,
                            test_size=max_test_group_size if max_test_group_size > 0 else None,
                            gap=embargo_train_test)
        split_indices = [(train_idx, valid_idx) for (train_idx, valid_idx) in cv.split(df)]
    elif cv_method == 'cpcv':
        print('CombinatorialPurgedGroupKFold(', folds, cpcv_test_groups, embargo_train_test, ')')
        cv = CombinatorialPurgedGroupKFold(n_splits = folds, n_test_splits = cpcv_test_groups, purge = embargo_train_test, pctEmbargo = 0)
        split_indices = [(train_idx, test_idx, embargo_idx) for (train_idx, test_idx, embargo_idx) in cv.split(df, None, df[time_column])]
    elif cv_method == 'pgts':
        print('PurgedGroupTimeSeriesSplit(', folds, max_train_group_size, max_test_group_size, embargo_train_test, ')')
        cv = PurgedGroupTimeSeriesSplit(n_splits=folds, train_set_size = max_train_group_size, test_set_size = max_test_group_size, embargo_size=embargo_train_test, recent_or_spread_folds='recent')
        split_indices = [(train_idx, valid_idx, embargo_idx) for (train_idx, valid_idx, embargo_idx) in cv.split(df, None, groups=df[time_column])]
    elif cv_method == 'cpcv_pgts_nested':
        print('CombinatorialPurgedGroupKFoldTimeSeries(', folds, ensemble_nested_folds, cpcv_test_groups, embargo_train_test, max_train_group_size, max_test_group_size, ')')
        cv_ts = PurgedGroupTimeSeriesSplit(n_splits=folds, train_set_size = max_train_group_size, test_set_size = max_test_group_size, embargo_size=embargo_train_test, recent_or_spread_folds='recent')
        split_indices_ts = [(train_idx_ts, test_idx_ts, embargo_idx_ts) for (train_idx_ts, test_idx_ts, embargo_idx_ts) in cv_ts.split(df, None, df[time_column])]
        split_indices = []
        for i in range(folds):
            (train_idx_ts, test_idx_ts, embargo_idx_ts) = split_indices_ts[i]
            cv_cpcv = CombinatorialPurgedGroupKFold(n_splits = ensemble_nested_folds, n_test_splits = cpcv_test_groups, purge = embargo_train_test, pctEmbargo = 0)
            split_indices_cpcv = [(train_idx_cpcv, test_idx_cpcv, embargo_idx_cpcv) for (train_idx_cpcv, test_idx_cpcv, embargo_idx_cpcv) in cv_cpcv.split(df.loc[train_idx_ts, :], None, df.loc[train_idx_ts, time_column])]
###            split_indices.append((split_indices_cpcv, train_idx_ts, test_idx_ts, embargo_idx_ts))
            inner_folds = ensemble_nested_folds if folds_head <= 0 else min(folds_head, ensemble_nested_folds)
            for j in range(inner_folds):
                (train_idx_inner, test_idx_inner, embargo_idx_inner) = split_indices_cpcv[j]
                assert (len(np.intersect1d(train_idx_inner, test_idx_ts, assume_unique=True)) == 0)
                assert (len(np.intersect1d(test_idx_inner, test_idx_ts, assume_unique=True)) == 0)
                assert (len(np.intersect1d(embargo_idx_inner, test_idx_ts, assume_unique=True)) == 0)
                assert (len(np.intersect1d(train_idx_inner, embargo_idx_ts, assume_unique=True)) == 0)
                assert (len(np.intersect1d(test_idx_inner, embargo_idx_ts, assume_unique=True)) == 0)
                assert (len(np.intersect1d(embargo_idx_inner, embargo_idx_ts, assume_unique=True)) == 0)
                split_indices.append((train_idx_inner, test_idx_inner, embargo_idx_inner, test_idx_ts, embargo_idx_ts, i))
    elif cv_method == 'pgts_nested':
        print('TimeSeriesNested(', folds, embargo_train_test, max_train_group_size, max_valid_group_size, max_test_group_size, ')')
        cv_ts1 = PurgedGroupTimeSeriesSplit(n_splits=folds, train_set_size = max_train_group_size, test_set_size = max_test_group_size, embargo_size=embargo_train_test, recent_or_spread_folds='recent')
        split_indices_ts1 = [(train_idx_ts, test_idx_ts, embargo_idx_ts) for (train_idx_ts, test_idx_ts, embargo_idx_ts) in cv_ts1.split(df, None, df[time_column])]
        split_indices = []
        for i in range(folds):
            (train_idx_ts1, test_idx_ts1, embargo_idx_ts1) = split_indices_ts1[i]
            cv_ts2 = PurgedGroupTimeSeriesSplit(n_splits=ensemble_nested_folds, train_set_size = max_train_group_size - ensemble_nested_folds * max_valid_group_size - ensemble_nested_folds * embargo_train_test, test_set_size = max_valid_group_size, embargo_size=embargo_train_test, recent_or_spread_folds='recent')
            split_indices_ts2 = [(train_idx_ts2, test_idx_ts2, embargo_idx_ts2) for (train_idx_ts2, test_idx_ts2, embargo_idx_ts2) in cv_ts2.split(df.loc[train_idx_ts1, :], None, df.loc[train_idx_ts1, time_column])]
            inner_folds = ensemble_nested_folds if folds_head <= 0 else min(folds_head, ensemble_nested_folds)
            for j in range(inner_folds):
                (train_idx_inner, test_idx_inner, embargo_idx_inner) = split_indices_ts2[j]
                assert (len(np.intersect1d(train_idx_inner, test_idx_ts1, assume_unique=True)) == 0)
                assert (len(np.intersect1d(test_idx_inner, test_idx_ts1, assume_unique=True)) == 0)
                assert (len(np.intersect1d(embargo_idx_inner, test_idx_ts1, assume_unique=True)) == 0)
                assert (len(np.intersect1d(train_idx_inner, embargo_idx_ts1, assume_unique=True)) == 0)
                assert (len(np.intersect1d(test_idx_inner, embargo_idx_ts1, assume_unique=True)) == 0)
                assert (len(np.intersect1d(embargo_idx_inner, embargo_idx_ts1, assume_unique=True)) == 0)
                split_indices.append((train_idx_inner, test_idx_inner, embargo_idx_inner, test_idx_ts1, embargo_idx_ts1, i))
    if do_plots:
        if cv_method in ['cpcv', 'pgts']:
            plot_combpurgecv_indices(split_indices, cv, df, conf_string = '%s_%d_%d_%d'%(cv_method, folds, cpcv_test_groups, embargo_train_test))
        elif cv_method == 'cpcv_pgts_nested':
            pass 
        elif cv_method == 'pgts_nested':
            pass 
        else:
            plot_cv_indices(split_indices, cv, df, conf_string = '%s_%d_%d_%d_%d_%d_%d'%(cv_method, folds, max_train_group_size, max_test_group_size, embargo_train_test, int(kfold_shuffle), seed if seed is not None else -1))
    if folds_head > 0 and cv_method not in ['cpcv_pgts_nested', 'pgts']:
        return split_indices[:folds_head]
    else:
        return split_indices
