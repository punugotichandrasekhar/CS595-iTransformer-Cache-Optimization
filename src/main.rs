use candle_core::{
    DType,
    Device,
    Result as CandleResult,
    Tensor,
};

use candle_nn::{
    layer_norm,
    linear,
    ops,
    Activation,
    AdamW,
    LayerNorm,
    LayerNormConfig,
    Linear,
    Module,
    Optimizer,
    VarBuilder,
    VarMap,
};

use csv::StringRecord;

use std::cmp::Ordering;
use std::collections::HashMap;
use std::error::Error;
use std::hint::black_box;
use std::time::Instant;


// ============================================================
// DATA CONFIGURATION
// ============================================================

const TRACE_FILE: &str =
    "20240115_data-00000-of-00100";

const HISTORY_LEN: usize = 32;
const NUM_VARIABLES: usize = 8;

const TRAIN_RATIO: f32 = 0.80;


// ============================================================
// ITRANSFORMER CONFIGURATION
// ============================================================

const D_MODEL: usize = 4;
const NUM_HEADS: usize = 1;
const HEAD_DIM: usize =
    D_MODEL / NUM_HEADS;

const FF_DIM: usize = 8;

const BATCH_SIZE: usize = 32;
const EPOCHS: usize = 20;
const LEARNING_RATE: f64 = 0.001;


// ============================================================
// REDUCED CACHE CAPACITY
// ============================================================

const KIB: u64 = 1024;
const MIB: u64 = 1024 * 1024;

const DRAM_CAPACITY: u64 =
    512 * KIB;

const SSD_CAPACITY: u64 =
    2 * MIB;

const NVME_CAPACITY: u64 =
    4 * MIB;


// ============================================================
// THRESHOLD SWEEP
// ============================================================

const THRESHOLD_PAIRS:
    [(f32, f32); 5] =
[
    (0.70, 0.40),
    (0.75, 0.45),
    (0.80, 0.50),
    (0.85, 0.55),
    (0.90, 0.60),
];


// ============================================================
// I/O EVENT
// ============================================================

#[derive(Debug, Clone)]
struct IoEvent {
    start_time: f64,
    file_offset: f64,

    request_io_size: f64,
    disk_io_size: f64,

    disk_time: f64,
    simulated_latency: f64,

    from_flash_cache: f32,
    cache_hit: f32,
}


// ============================================================
// SAMPLE
// ============================================================

struct Sample {
    features: Vec<f32>,

    target: f32,

    target_time: f64,

    // Cache block identity:
    // filename + file offset
    blob_id: String,

    request_size_bytes: u64,
}


// ============================================================
// CACHE TIER
// ============================================================

#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
)]
enum Tier {
    Dram,
    Ssd,
    Nvme,
}

impl Tier {
    fn rank(&self) -> usize {
        match self {
            Tier::Dram => 0,
            Tier::Ssd => 1,
            Tier::Nvme => 2,
        }
    }
}


// ============================================================
// CACHE STATISTICS
// ============================================================

#[derive(
    Default,
    Clone,
)]
struct CacheStats {
    accesses: u64,

    dram_hits: u64,
    ssd_hits: u64,
    nvme_hits: u64,

    misses: u64,

    promotions: u64,
    demotions: u64,
    evictions: u64,

    bytes_moved: u64,

    bytes_requested: u64,
    bytes_missed: u64,
}

impl CacheStats {
    fn total_hits(&self) -> u64 {
        self.dram_hits
            + self.ssd_hits
            + self.nvme_hits
    }

    fn hit_ratio(&self) -> f64 {
        if self.accesses == 0 {
            0.0
        } else {
            self.total_hits() as f64
                / self.accesses as f64
        }
    }

    fn miss_ratio(&self) -> f64 {
        if self.accesses == 0 {
            0.0
        } else {
            self.misses as f64
                / self.accesses as f64
        }
    }

    fn byte_miss_ratio(&self) -> f64 {
        if self.bytes_requested == 0 {
            0.0
        } else {
            self.bytes_missed as f64
                / self.bytes_requested as f64
        }
    }
}


// ============================================================
// SCORE CACHE ENTRY
// ============================================================

#[derive(Debug, Clone)]
struct ScoreCacheEntry {
    tier: Tier,

    size_bytes: u64,

    score: f32,

    last_access: u64,
}


// ============================================================
// SCORE-BASED PLACEMENT ENGINE
// ============================================================

struct ScorePlacementEngine {
    entries:
        HashMap<
            String,
            ScoreCacheEntry,
        >,

    dram_capacity: u64,
    ssd_capacity: u64,
    nvme_capacity: u64,

    dram_used: u64,
    ssd_used: u64,
    nvme_used: u64,

    dram_threshold: f32,
    ssd_threshold: f32,

    access_counter: u64,

    stats: CacheStats,
}


impl ScorePlacementEngine {
    fn new(
        dram_capacity: u64,
        ssd_capacity: u64,
        nvme_capacity: u64,
        dram_threshold: f32,
        ssd_threshold: f32,
    ) -> Self {
        Self {
            entries:
                HashMap::new(),

            dram_capacity,
            ssd_capacity,
            nvme_capacity,

            dram_used: 0,
            ssd_used: 0,
            nvme_used: 0,

            dram_threshold,
            ssd_threshold,

            access_counter: 0,

            stats:
                CacheStats::default(),
        }
    }


    fn desired_tier(
        &self,
        score: f32,
    ) -> Tier {
        if score
            >= self.dram_threshold
        {
            Tier::Dram
        } else if score
            >= self.ssd_threshold
        {
            Tier::Ssd
        } else {
            Tier::Nvme
        }
    }


    fn capacity(
        &self,
        tier: Tier,
    ) -> u64 {
        match tier {
            Tier::Dram =>
                self.dram_capacity,

            Tier::Ssd =>
                self.ssd_capacity,

            Tier::Nvme =>
                self.nvme_capacity,
        }
    }


    fn used(
        &self,
        tier: Tier,
    ) -> u64 {
        match tier {
            Tier::Dram =>
                self.dram_used,

            Tier::Ssd =>
                self.ssd_used,

            Tier::Nvme =>
                self.nvme_used,
        }
    }


    fn add_used(
        &mut self,
        tier: Tier,
        bytes: u64,
    ) {
        match tier {
            Tier::Dram =>
                self.dram_used += bytes,

            Tier::Ssd =>
                self.ssd_used += bytes,

            Tier::Nvme =>
                self.nvme_used += bytes,
        }
    }


    fn subtract_used(
        &mut self,
        tier: Tier,
        bytes: u64,
    ) {
        match tier {
            Tier::Dram => {
                self.dram_used =
                    self.dram_used
                        .saturating_sub(
                            bytes
                        );
            }

            Tier::Ssd => {
                self.ssd_used =
                    self.ssd_used
                        .saturating_sub(
                            bytes
                        );
            }

            Tier::Nvme => {
                self.nvme_used =
                    self.nvme_used
                        .saturating_sub(
                            bytes
                        );
            }
        }
    }


    fn choose_tier_for_size(
        &self,
        desired: Tier,
        size_bytes: u64,
    ) -> Option<Tier> {
        match desired {
            Tier::Dram => {
                if size_bytes
                    <= self.dram_capacity
                {
                    Some(Tier::Dram)
                } else if size_bytes
                    <= self.ssd_capacity
                {
                    Some(Tier::Ssd)
                } else if size_bytes
                    <= self.nvme_capacity
                {
                    Some(Tier::Nvme)
                } else {
                    None
                }
            }

            Tier::Ssd => {
                if size_bytes
                    <= self.ssd_capacity
                {
                    Some(Tier::Ssd)
                } else if size_bytes
                    <= self.nvme_capacity
                {
                    Some(Tier::Nvme)
                } else {
                    None
                }
            }

            Tier::Nvme => {
                if size_bytes
                    <= self.nvme_capacity
                {
                    Some(Tier::Nvme)
                } else {
                    None
                }
            }
        }
    }


    // Lowest model score first.
    // Oldest access breaks ties.

    fn select_victim(
        &self,
        tier: Tier,
        excluded_blob:
            Option<&str>,
    ) -> Option<String> {
        self.entries
            .iter()
            .filter(
                |(blob_id, entry)| {
                    if entry.tier != tier {
                        return false;
                    }

                    if let Some(
                        excluded
                    ) =
                        excluded_blob
                    {
                        if blob_id
                            .as_str()
                            == excluded
                        {
                            return false;
                        }
                    }

                    true
                }
            )
            .min_by(
                |(_, a), (_, b)| {
                    a.score
                        .partial_cmp(
                            &b.score
                        )
                        .unwrap_or(
                            Ordering::Equal
                        )
                        .then_with(
                            || {
                                a.last_access
                                    .cmp(
                                        &b.last_access
                                    )
                            }
                        )
                }
            )
            .map(
                |(blob_id, _)|
                    blob_id.clone()
            )
    }


    fn evict_blob(
        &mut self,
        blob_id: &str,
    ) {
        if let Some(entry) =
            self.entries.remove(
                blob_id
            )
        {
            self.subtract_used(
                entry.tier,
                entry.size_bytes,
            );

            self.stats.evictions +=
                1;
        }
    }


    fn ensure_space(
        &mut self,
        tier: Tier,
        required_bytes: u64,
        excluded_blob:
            Option<&str>,
    ) {
        if required_bytes
            > self.capacity(tier)
        {
            return;
        }


        while self.used(tier)
            + required_bytes
            > self.capacity(tier)
        {
            let victim =
                self.select_victim(
                    tier,
                    excluded_blob,
                );


            let Some(victim_id) =
                victim
            else {
                break;
            };


            let victim_entry =
                match self.entries
                    .get(
                        &victim_id
                    )
                    .cloned()
                {
                    Some(value) =>
                        value,

                    None =>
                        break,
                };


            match tier {
                Tier::Dram => {
                    if victim_entry
                        .size_bytes
                        <= self
                            .ssd_capacity
                    {
                        self.relocate_blob(
                            &victim_id,
                            Tier::Ssd,
                        );
                    } else if victim_entry
                        .size_bytes
                        <= self
                            .nvme_capacity
                    {
                        self.relocate_blob(
                            &victim_id,
                            Tier::Nvme,
                        );
                    } else {
                        self.evict_blob(
                            &victim_id
                        );
                    }
                }

                Tier::Ssd => {
                    if victim_entry
                        .size_bytes
                        <= self
                            .nvme_capacity
                    {
                        self.relocate_blob(
                            &victim_id,
                            Tier::Nvme,
                        );
                    } else {
                        self.evict_blob(
                            &victim_id
                        );
                    }
                }

                Tier::Nvme => {
                    self.evict_blob(
                        &victim_id
                    );
                }
            }
        }
    }


    fn relocate_blob(
        &mut self,
        blob_id: &str,
        new_tier: Tier,
    ) {
        let Some(old_entry) =
            self.entries
                .get(blob_id)
                .cloned()
        else {
            return;
        };


        if old_entry.tier
            == new_tier
        {
            return;
        }


        if old_entry.size_bytes
            > self.capacity(
                new_tier
            )
        {
            return;
        }


        self.ensure_space(
            new_tier,
            old_entry.size_bytes,
            Some(blob_id),
        );


        if self.used(new_tier)
            + old_entry.size_bytes
            > self.capacity(
                new_tier
            )
        {
            return;
        }


        self.subtract_used(
            old_entry.tier,
            old_entry.size_bytes,
        );


        self.add_used(
            new_tier,
            old_entry.size_bytes,
        );


        if new_tier.rank()
            < old_entry
                .tier
                .rank()
        {
            self.stats.promotions +=
                1;
        } else {
            self.stats.demotions +=
                1;
        }


        self.stats.bytes_moved +=
            old_entry.size_bytes;


        if let Some(entry) =
            self.entries
                .get_mut(
                    blob_id
                )
        {
            entry.tier =
                new_tier;
        }
    }


    fn process_access(
        &mut self,
        blob_id: &str,
        size_bytes: u64,
        score: f32,
    ) {
        self.access_counter += 1;

        self.stats.accesses += 1;

        self.stats.bytes_requested +=
            size_bytes;


        let desired =
            self.desired_tier(
                score
            );


        // ====================================================
        // EXISTING BLOCK = HIT
        // ====================================================

        if let Some(existing) =
            self.entries
                .get(blob_id)
                .cloned()
        {
            match existing.tier {
                Tier::Dram => {
                    self.stats
                        .dram_hits += 1;
                }

                Tier::Ssd => {
                    self.stats
                        .ssd_hits += 1;
                }

                Tier::Nvme => {
                    self.stats
                        .nvme_hits += 1;
                }
            }


            if let Some(entry) =
                self.entries
                    .get_mut(
                        blob_id
                    )
            {
                entry.score =
                    score;

                entry.last_access =
                    self.access_counter;
            }


            if let Some(
                actual_desired
            ) =
                self.choose_tier_for_size(
                    desired,
                    existing.size_bytes,
                )
            {
                if existing.tier
                    != actual_desired
                {
                    self.relocate_blob(
                        blob_id,
                        actual_desired,
                    );
                }
            }


            return;
        }


        // ====================================================
        // MISS
        // ====================================================

        self.stats.misses += 1;

        self.stats.bytes_missed +=
            size_bytes;


        let Some(actual_tier) =
            self.choose_tier_for_size(
                desired,
                size_bytes,
            )
        else {
            return;
        };


        self.ensure_space(
            actual_tier,
            size_bytes,
            None,
        );


        if self.used(actual_tier)
            + size_bytes
            > self.capacity(
                actual_tier
            )
        {
            return;
        }


        self.add_used(
            actual_tier,
            size_bytes,
        );


        self.entries.insert(
            blob_id.to_string(),

            ScoreCacheEntry {
                tier:
                    actual_tier,

                size_bytes,

                score,

                last_access:
                    self.access_counter,
            },
        );
    }
}


// ============================================================
// LRU CACHE ENTRY
// ============================================================

#[derive(Debug, Clone)]
struct LruCacheEntry {
    tier: Tier,

    size_bytes: u64,

    last_access: u64,
}


// ============================================================
// THREE-TIER LRU
// ============================================================

struct LruPlacementEngine {
    entries:
        HashMap<
            String,
            LruCacheEntry,
        >,

    dram_capacity: u64,
    ssd_capacity: u64,
    nvme_capacity: u64,

    dram_used: u64,
    ssd_used: u64,
    nvme_used: u64,

    access_counter: u64,

    stats: CacheStats,
}


impl LruPlacementEngine {
    fn new(
        dram_capacity: u64,
        ssd_capacity: u64,
        nvme_capacity: u64,
    ) -> Self {
        Self {
            entries:
                HashMap::new(),

            dram_capacity,
            ssd_capacity,
            nvme_capacity,

            dram_used: 0,
            ssd_used: 0,
            nvme_used: 0,

            access_counter: 0,

            stats:
                CacheStats::default(),
        }
    }


    fn capacity(
        &self,
        tier: Tier,
    ) -> u64 {
        match tier {
            Tier::Dram =>
                self.dram_capacity,

            Tier::Ssd =>
                self.ssd_capacity,

            Tier::Nvme =>
                self.nvme_capacity,
        }
    }


    fn used(
        &self,
        tier: Tier,
    ) -> u64 {
        match tier {
            Tier::Dram =>
                self.dram_used,

            Tier::Ssd =>
                self.ssd_used,

            Tier::Nvme =>
                self.nvme_used,
        }
    }


    fn add_used(
        &mut self,
        tier: Tier,
        bytes: u64,
    ) {
        match tier {
            Tier::Dram =>
                self.dram_used += bytes,

            Tier::Ssd =>
                self.ssd_used += bytes,

            Tier::Nvme =>
                self.nvme_used += bytes,
        }
    }


    fn subtract_used(
        &mut self,
        tier: Tier,
        bytes: u64,
    ) {
        match tier {
            Tier::Dram => {
                self.dram_used =
                    self.dram_used
                        .saturating_sub(
                            bytes
                        );
            }

            Tier::Ssd => {
                self.ssd_used =
                    self.ssd_used
                        .saturating_sub(
                            bytes
                        );
            }

            Tier::Nvme => {
                self.nvme_used =
                    self.nvme_used
                        .saturating_sub(
                            bytes
                        );
            }
        }
    }


    fn fastest_tier_for_size(
        &self,
        size_bytes: u64,
    ) -> Option<Tier> {
        if size_bytes
            <= self.dram_capacity
        {
            Some(Tier::Dram)
        } else if size_bytes
            <= self.ssd_capacity
        {
            Some(Tier::Ssd)
        } else if size_bytes
            <= self.nvme_capacity
        {
            Some(Tier::Nvme)
        } else {
            None
        }
    }


    fn select_lru_victim(
        &self,
        tier: Tier,
        excluded_blob:
            Option<&str>,
    ) -> Option<String> {
        self.entries
            .iter()
            .filter(
                |(blob_id, entry)| {
                    if entry.tier != tier {
                        return false;
                    }

                    if let Some(
                        excluded
                    ) =
                        excluded_blob
                    {
                        if blob_id
                            .as_str()
                            == excluded
                        {
                            return false;
                        }
                    }

                    true
                }
            )
            .min_by_key(
                |(_, entry)|
                    entry.last_access
            )
            .map(
                |(blob_id, _)|
                    blob_id.clone()
            )
    }


    fn evict_blob(
        &mut self,
        blob_id: &str,
    ) {
        if let Some(entry) =
            self.entries.remove(
                blob_id
            )
        {
            self.subtract_used(
                entry.tier,
                entry.size_bytes,
            );

            self.stats.evictions +=
                1;
        }
    }


    fn ensure_space(
        &mut self,
        tier: Tier,
        required_bytes: u64,
        excluded_blob:
            Option<&str>,
    ) {
        if required_bytes
            > self.capacity(tier)
        {
            return;
        }


        while self.used(tier)
            + required_bytes
            > self.capacity(tier)
        {
            let victim =
                self.select_lru_victim(
                    tier,
                    excluded_blob,
                );


            let Some(victim_id) =
                victim
            else {
                break;
            };


            let victim_entry =
                match self.entries
                    .get(
                        &victim_id
                    )
                    .cloned()
                {
                    Some(value) =>
                        value,

                    None =>
                        break,
                };


            match tier {
                Tier::Dram => {
                    if victim_entry
                        .size_bytes
                        <= self
                            .ssd_capacity
                    {
                        self.relocate_blob(
                            &victim_id,
                            Tier::Ssd,
                        );
                    } else if victim_entry
                        .size_bytes
                        <= self
                            .nvme_capacity
                    {
                        self.relocate_blob(
                            &victim_id,
                            Tier::Nvme,
                        );
                    } else {
                        self.evict_blob(
                            &victim_id
                        );
                    }
                }

                Tier::Ssd => {
                    if victim_entry
                        .size_bytes
                        <= self
                            .nvme_capacity
                    {
                        self.relocate_blob(
                            &victim_id,
                            Tier::Nvme,
                        );
                    } else {
                        self.evict_blob(
                            &victim_id
                        );
                    }
                }

                Tier::Nvme => {
                    self.evict_blob(
                        &victim_id
                    );
                }
            }
        }
    }


    fn relocate_blob(
        &mut self,
        blob_id: &str,
        new_tier: Tier,
    ) {
        let Some(old_entry) =
            self.entries
                .get(blob_id)
                .cloned()
        else {
            return;
        };


        if old_entry.tier
            == new_tier
        {
            return;
        }


        if old_entry.size_bytes
            > self.capacity(
                new_tier
            )
        {
            return;
        }


        self.ensure_space(
            new_tier,
            old_entry.size_bytes,
            Some(blob_id),
        );


        if self.used(new_tier)
            + old_entry.size_bytes
            > self.capacity(
                new_tier
            )
        {
            return;
        }


        self.subtract_used(
            old_entry.tier,
            old_entry.size_bytes,
        );


        self.add_used(
            new_tier,
            old_entry.size_bytes,
        );


        if new_tier.rank()
            < old_entry
                .tier
                .rank()
        {
            self.stats.promotions +=
                1;
        } else {
            self.stats.demotions +=
                1;
        }


        self.stats.bytes_moved +=
            old_entry.size_bytes;


        if let Some(entry) =
            self.entries
                .get_mut(
                    blob_id
                )
        {
            entry.tier =
                new_tier;
        }
    }


    fn process_access(
        &mut self,
        blob_id: &str,
        size_bytes: u64,
    ) {
        self.access_counter += 1;

        self.stats.accesses += 1;

        self.stats.bytes_requested +=
            size_bytes;


        // ====================================================
        // HIT
        // ====================================================

        if let Some(existing) =
            self.entries
                .get(blob_id)
                .cloned()
        {
            match existing.tier {
                Tier::Dram => {
                    self.stats
                        .dram_hits += 1;
                }

                Tier::Ssd => {
                    self.stats
                        .ssd_hits += 1;
                }

                Tier::Nvme => {
                    self.stats
                        .nvme_hits += 1;
                }
            }


            if let Some(entry) =
                self.entries
                    .get_mut(
                        blob_id
                    )
            {
                entry.last_access =
                    self.access_counter;
            }


            if let Some(
                fastest_tier
            ) =
                self.fastest_tier_for_size(
                    existing.size_bytes
                )
            {
                if existing.tier
                    != fastest_tier
                {
                    self.relocate_blob(
                        blob_id,
                        fastest_tier,
                    );
                }
            }


            return;
        }


        // ====================================================
        // MISS
        // ====================================================

        self.stats.misses += 1;

        self.stats.bytes_missed +=
            size_bytes;


        let Some(initial_tier) =
            self.fastest_tier_for_size(
                size_bytes
            )
        else {
            return;
        };


        self.ensure_space(
            initial_tier,
            size_bytes,
            None,
        );


        if self.used(initial_tier)
            + size_bytes
            > self.capacity(
                initial_tier
            )
        {
            return;
        }


        self.add_used(
            initial_tier,
            size_bytes,
        );


        self.entries.insert(
            blob_id.to_string(),

            LruCacheEntry {
                tier:
                    initial_tier,

                size_bytes,

                last_access:
                    self.access_counter,
            },
        );
    }
}


// ============================================================
// SWEEP RESULT
// ============================================================

struct SweepResult {
    dram_threshold: f32,
    ssd_threshold: f32,

    stats: CacheStats,

    dram_used: u64,
    ssd_used: u64,
    nvme_used: u64,

    blocks_managed: usize,
}


// ============================================================
// CSV HELPERS
// ============================================================

fn column_index(
    headers: &StringRecord,
    name: &str,
) -> usize {
    headers
        .iter()
        .position(
            |h| h == name
        )
        .unwrap_or_else(
            || {
                panic!(
                    "Column '{}' not found",
                    name
                )
            }
        )
}


fn parse_f64(
    value: Option<&str>,
) -> f64 {
    value
        .unwrap_or("0")
        .parse::<f64>()
        .unwrap_or(0.0)
}


fn parse_f32(
    value: Option<&str>,
) -> f32 {
    value
        .unwrap_or("0")
        .parse::<f32>()
        .unwrap_or(0.0)
}


// ============================================================
// NORMALIZATION
// ============================================================

fn calculate_feature_stats(
    samples: &[Sample],
) -> (Vec<f32>, Vec<f32>) {
    let mut sums =
        vec![
            0.0f64;
            NUM_VARIABLES
        ];

    let mut squares =
        vec![
            0.0f64;
            NUM_VARIABLES
        ];


    let count =
        samples.len()
            * HISTORY_LEN;


    for sample in samples {
        for variable in
            0..NUM_VARIABLES
        {
            for t in
                0..HISTORY_LEN
            {
                let index =
                    variable
                        * HISTORY_LEN
                        + t;


                let value =
                    sample.features[
                        index
                    ] as f64;


                sums[variable] +=
                    value;


                squares[variable] +=
                    value * value;
            }
        }
    }


    let mut means =
        vec![
            0.0f32;
            NUM_VARIABLES
        ];


    let mut stds =
        vec![
            0.0f32;
            NUM_VARIABLES
        ];


    for variable in
        0..NUM_VARIABLES
    {
        let mean =
            sums[variable]
                / count as f64;


        let variance =
            squares[variable]
                / count as f64
                - mean * mean;


        let std =
            variance
                .max(1e-12)
                .sqrt();


        means[variable] =
            mean as f32;


        stds[variable] =
            std as f32;
    }


    (
        means,
        stds,
    )
}


fn normalized_flat_data(
    samples: &[Sample],
    means: &[f32],
    stds: &[f32],
) -> Vec<f32> {
    let mut output =
        Vec::with_capacity(
            samples.len()
                * NUM_VARIABLES
                * HISTORY_LEN,
        );


    for sample in samples {
        for variable in
            0..NUM_VARIABLES
        {
            for t in
                0..HISTORY_LEN
            {
                let index =
                    variable
                        * HISTORY_LEN
                        + t;


                let value =
                    sample.features[
                        index
                    ];


                output.push(
                    (
                        value
                            - means[
                                variable
                            ]
                    )
                        /
                        stds[
                            variable
                        ]
                );
            }
        }
    }


    output
}


// ============================================================
// INVERTED TRANSFORMER
// ============================================================

struct InvertedTransformer {
    history_embedding: Linear,

    q_layer: Linear,
    k_layer: Linear,
    v_layer: Linear,

    attention_output: Linear,

    norm1: LayerNorm,

    ff1: Linear,
    ff2: Linear,

    norm2: LayerNorm,

    prediction_head: Linear,
}


impl InvertedTransformer {
    fn new(
        vb: VarBuilder<'_>,
    ) -> CandleResult<Self> {
        Ok(Self {
            history_embedding:
                linear(
                    HISTORY_LEN,
                    D_MODEL,
                    vb.pp(
                        "history_embedding"
                    ),
                )?,

            q_layer:
                linear(
                    D_MODEL,
                    D_MODEL,
                    vb.pp("query"),
                )?,

            k_layer:
                linear(
                    D_MODEL,
                    D_MODEL,
                    vb.pp("key"),
                )?,

            v_layer:
                linear(
                    D_MODEL,
                    D_MODEL,
                    vb.pp("value"),
                )?,

            attention_output:
                linear(
                    D_MODEL,
                    D_MODEL,
                    vb.pp(
                        "attention_output"
                    ),
                )?,

            norm1:
                layer_norm(
                    D_MODEL,
                    LayerNormConfig::default(),
                    vb.pp("norm1"),
                )?,

            ff1:
                linear(
                    D_MODEL,
                    FF_DIM,
                    vb.pp("ff1"),
                )?,

            ff2:
                linear(
                    FF_DIM,
                    D_MODEL,
                    vb.pp("ff2"),
                )?,

            norm2:
                layer_norm(
                    D_MODEL,
                    LayerNormConfig::default(),
                    vb.pp("norm2"),
                )?,

            prediction_head:
                linear(
                    NUM_VARIABLES
                        * D_MODEL,
                    1,
                    vb.pp(
                        "prediction_head"
                    ),
                )?,
        })
    }


    fn forward(
        &self,
        input: &Tensor,
    ) -> CandleResult<Tensor> {
        let batch_size =
            input.dim(0)?;


        // ====================================================
        // [B, 8, 32]
        // ->
        // [B, 8, 4]
        // ====================================================

        let history_flat =
            input.reshape((
                batch_size
                    * NUM_VARIABLES,
                HISTORY_LEN,
            ))?;


        let x =
            self.history_embedding
                .forward(
                    &history_flat
                )?
                .reshape((
                    batch_size,
                    NUM_VARIABLES,
                    D_MODEL,
                ))?;


        let flat =
            x.reshape((
                batch_size
                    * NUM_VARIABLES,
                D_MODEL,
            ))?;


        // ====================================================
        // QUERY
        // ====================================================

        let q =
            self.q_layer
                .forward(
                    &flat
                )?
                .reshape((
                    batch_size,
                    NUM_VARIABLES,
                    NUM_HEADS,
                    HEAD_DIM,
                ))?
                .transpose(
                    1,
                    2,
                )?
                .contiguous()?;


        // ====================================================
        // KEY
        // ====================================================

        let k =
            self.k_layer
                .forward(
                    &flat
                )?
                .reshape((
                    batch_size,
                    NUM_VARIABLES,
                    NUM_HEADS,
                    HEAD_DIM,
                ))?
                .transpose(
                    1,
                    2,
                )?
                .contiguous()?;


        // ====================================================
        // VALUE
        // ====================================================

        let v =
            self.v_layer
                .forward(
                    &flat
                )?
                .reshape((
                    batch_size,
                    NUM_VARIABLES,
                    NUM_HEADS,
                    HEAD_DIM,
                ))?
                .transpose(
                    1,
                    2,
                )?
                .contiguous()?;


        let k_t =
            k.transpose(
                2,
                3,
            )?
            .contiguous()?;


        // ====================================================
        // 8 x 8 ATTENTION
        // ====================================================

        let scores =
            q.matmul(
                &k_t
            )?;


        let scale =
            1.0
                /
                (
                    HEAD_DIM
                        as f64
                ).sqrt();


        let scores =
            scores.affine(
                scale,
                0.0,
            )?;


        let weights =
            ops::softmax(
                &scores,
                3,
            )?
            .contiguous()?;


        let heads =
            weights.matmul(
                &v
            )?;


        let concatenated =
            heads
                .transpose(
                    1,
                    2,
                )?
                .contiguous()?
                .reshape((
                    batch_size,
                    NUM_VARIABLES,
                    D_MODEL,
                ))?;


        let attention_flat =
            concatenated.reshape((
                batch_size
                    * NUM_VARIABLES,
                D_MODEL,
            ))?;


        let attention =
            self.attention_output
                .forward(
                    &attention_flat
                )?
                .reshape((
                    batch_size,
                    NUM_VARIABLES,
                    D_MODEL,
                ))?;


        // ====================================================
        // RESIDUAL + NORM
        // ====================================================

        let residual1 =
            (&x + &attention)?;


        let norm1 =
            self.norm1
                .forward(
                    &residual1
                )?;


        // ====================================================
        // FEED-FORWARD
        // ====================================================

        let ff_input =
            norm1.reshape((
                batch_size
                    * NUM_VARIABLES,
                D_MODEL,
            ))?;


        let hidden =
            self.ff1
                .forward(
                    &ff_input
                )?;


        let hidden =
            Activation::Gelu
                .forward(
                    &hidden
                )?;


        let ff_output =
            self.ff2
                .forward(
                    &hidden
                )?
                .reshape((
                    batch_size,
                    NUM_VARIABLES,
                    D_MODEL,
                ))?;


        let residual2 =
            (
                &norm1
                    + &ff_output
            )?;


        let encoded =
            self.norm2
                .forward(
                    &residual2
                )?;


        let encoded_flat =
            encoded.reshape((
                batch_size,
                NUM_VARIABLES
                    * D_MODEL,
            ))?;


        self.prediction_head
            .forward(
                &encoded_flat
            )
    }
}


// ============================================================
// RUN SCORE POLICY
// ============================================================

fn run_score_policy(
    test_samples: &[Sample],
    test_scores: &[f32],
    dram_threshold: f32,
    ssd_threshold: f32,
) -> SweepResult {
    let mut engine =
        ScorePlacementEngine::new(
            DRAM_CAPACITY,
            SSD_CAPACITY,
            NVME_CAPACITY,
            dram_threshold,
            ssd_threshold,
        );


    for i in
        0..test_samples.len()
    {
        engine.process_access(
            &test_samples[i]
                .blob_id,

            test_samples[i]
                .request_size_bytes,

            test_scores[i],
        );
    }


    SweepResult {
        dram_threshold,
        ssd_threshold,

        stats:
            engine.stats.clone(),

        dram_used:
            engine.dram_used,

        ssd_used:
            engine.ssd_used,

        nvme_used:
            engine.nvme_used,

        blocks_managed:
            engine.entries.len(),
    }
}


// ============================================================
// ITRANSFORMER THROUGHPUT BENCHMARK
// ============================================================

fn run_throughput_benchmark(
    model: &InvertedTransformer,
    test_x: &Tensor,
    num_test: usize,
) -> CandleResult<()> {
    let batch_sizes = [
        1usize,
        4,
        8,
        16,
        32,
        64,
        128,
        256,
    ];


    const TARGET_PREDICTIONS: usize =
        1_000_000;


    println!();

    println!(
        "=============================================================="
    );

    println!(
        "337-PARAMETER ITRANSFORMER THROUGHPUT BENCHMARK"
    );

    println!(
        "=============================================================="
    );

    println!(
        "Target: 1,000,000 score predictions/sec"
    );

    println!(
        "Assumption: one blob-score decision = one I/O decision"
    );

    println!();


    println!(
        "{:<8} {:>16} {:>14} {:>14} {:>12} {:>12}",
        "Batch",
        "Predictions/s",
        "us/pred",
        "ms/batch",
        "% of 1M",
        "Gap"
    );


    println!(
        "--------------------------------------------------------------------------------"
    );


    let mut best_throughput =
        0.0f64;

    let mut best_batch =
        0usize;

    let mut best_batch_latency =
        0.0f64;


    for &batch_size in
        &batch_sizes
    {
        let batches_per_pass =
            (
                num_test
                    + batch_size
                    - 1
            )
                / batch_size;


        // ====================================================
        // WARM-UP
        // ====================================================

        for _ in 0..3 {
            for batch_index in
                0..batches_per_pass
            {
                let start =
                    batch_index
                        * batch_size;


                let batch_len =
                    std::cmp::min(
                        batch_size,
                        num_test - start,
                    );


                let batch_x =
                    test_x
                        .narrow(
                            0,
                            start,
                            batch_len,
                        )?
                        .contiguous()?;


                let logits =
                    model.forward(
                        &batch_x
                    )?;


                let scores =
                    ops::sigmoid(
                        &logits
                    )?;


                black_box(
                    &scores
                );
            }
        }


        // ====================================================
        // REPEAT ENOUGH FOR ~1 MILLION PREDICTIONS
        // ====================================================

        let repetitions =
            (
                TARGET_PREDICTIONS
                    + num_test
                    - 1
            )
                / num_test;


        let actual_predictions =
            repetitions
                * num_test;


        let actual_batches =
            repetitions
                * batches_per_pass;


        // ====================================================
        // TIMED REGION
        // ====================================================

        let timer =
            Instant::now();


        for _ in 0..repetitions {
            for batch_index in
                0..batches_per_pass
            {
                let start =
                    batch_index
                        * batch_size;


                let batch_len =
                    std::cmp::min(
                        batch_size,
                        num_test - start,
                    );


                let batch_x =
                    test_x
                        .narrow(
                            0,
                            start,
                            batch_len,
                        )?
                        .contiguous()?;


                let logits =
                    model.forward(
                        &batch_x
                    )?;


                // Final 0-1 score used by
                // placement engine.
                let scores =
                    ops::sigmoid(
                        &logits
                    )?;


                black_box(
                    &scores
                );
            }
        }


        let elapsed =
            timer.elapsed();


        let seconds =
            elapsed
                .as_secs_f64();


        let predictions_per_second =
            actual_predictions
                as f64
                / seconds;


        let microseconds_per_prediction =
            1_000_000.0
                / predictions_per_second;


        let milliseconds_per_batch =
            seconds
                * 1000.0
                /
                actual_batches
                    as f64;


        let percent_of_target =
            predictions_per_second
                / 1_000_000.0
                * 100.0;


        let gap_to_target =
            1_000_000.0
                / predictions_per_second;


        println!(
            "{:<8} {:>16.2} {:>14.4} {:>14.6} {:>11.2}% {:>10.2}x",
            batch_size,
            predictions_per_second,
            microseconds_per_prediction,
            milliseconds_per_batch,
            percent_of_target,
            gap_to_target
        );


        if predictions_per_second
            > best_throughput
        {
            best_throughput =
                predictions_per_second;

            best_batch =
                batch_size;

            best_batch_latency =
                milliseconds_per_batch;
        }
    }


    println!(
        "--------------------------------------------------------------------------------"
    );

    println!();

    println!(
        "BEST THROUGHPUT RESULT"
    );


    println!(
        "Batch size: {}",
        best_batch
    );


    println!(
        "Predictions/sec: {:.2}",
        best_throughput
    );


    println!(
        "IOPS-equivalent: {:.2}",
        best_throughput
    );


    println!(
        "Average batch compute latency: {:.6} ms",
        best_batch_latency
    );


    println!(
        "Average compute cost per score: {:.4} us",
        1_000_000.0
            / best_throughput
    );


    println!(
        "1M target achieved: {:.2}%",
        best_throughput
            / 1_000_000.0
            * 100.0
    );


    println!(
        "Gap to 1M: {:.2}x",
        1_000_000.0
            / best_throughput
    );


    println!();

    println!(
        "1M scores/sec requires approximately 1.0 us average compute per score."
    );


    println!(
        "=============================================================="
    );


    Ok(())
}


// ============================================================
// MAIN
// ============================================================

fn main()
    -> std::result::Result<
        (),
        Box<dyn Error>,
    >
{
    let device =
        Device::Cpu;


    println!(
        "Loading I/O trace..."
    );


    // ========================================================
    // PARAMETER COUNT
    // ========================================================

    let parameter_count =
        HISTORY_LEN * D_MODEL
        + D_MODEL

        + 3 * (
            D_MODEL * D_MODEL
            + D_MODEL
        )

        + D_MODEL * D_MODEL
        + D_MODEL

        + 4 * D_MODEL

        + D_MODEL * FF_DIM
        + FF_DIM

        + FF_DIM * D_MODEL
        + D_MODEL

        + NUM_VARIABLES
            * D_MODEL
        + 1;


    println!(
        "iTransformer parameters: {}",
        parameter_count
    );


    println!(
        "Approximate FP32 weight size: {:.2} KB",
        parameter_count
            as f64
            * 4.0
            / 1024.0
    );


    println!();


    // ========================================================
    // READ TRACE
    // ========================================================

    let mut reader =
        csv::Reader::from_path(
            TRACE_FILE
        )?;


    let headers =
        reader.headers()?
            .clone();


    let filename_col =
        column_index(
            &headers,
            "filename",
        );


    let offset_col =
        column_index(
            &headers,
            "file_offset",
        );


    let op_type_col =
        column_index(
            &headers,
            "op_type",
        );


    let flash_col =
        column_index(
            &headers,
            "from_flash_cache",
        );


    let cache_hit_col =
        column_index(
            &headers,
            "cache_hit",
        );


    let request_size_col =
        column_index(
            &headers,
            "request_io_size_bytes",
        );


    let disk_size_col =
        column_index(
            &headers,
            "disk_io_size_bytes",
        );


    let start_time_col =
        column_index(
            &headers,
            "start_time",
        );


    let disk_time_col =
        column_index(
            &headers,
            "disk_time",
        );


    let latency_col =
        column_index(
            &headers,
            "simulated_latency",
        );


    let mut events_by_file:
        HashMap<
            String,
            Vec<IoEvent>,
        > =
        HashMap::new();


    let mut valid_reads =
        0usize;


    for result in
        reader.records()
    {
        let record =
            result?;


        let op_type =
            record
                .get(
                    op_type_col
                )
                .unwrap_or("");


        if op_type != "READ" {
            continue;
        }


        let cache_hit_text =
            record
                .get(
                    cache_hit_col
                )
                .unwrap_or("-1");


        if cache_hit_text != "0"
            && cache_hit_text != "1"
        {
            continue;
        }


        valid_reads += 1;


        let filename =
            record
                .get(
                    filename_col
                )
                .unwrap_or("")
                .to_string();


        let event =
            IoEvent {
                start_time:
                    parse_f64(
                        record.get(
                            start_time_col
                        )
                    ),

                file_offset:
                    parse_f64(
                        record.get(
                            offset_col
                        )
                    ),

                request_io_size:
                    parse_f64(
                        record.get(
                            request_size_col
                        )
                    ),

                disk_io_size:
                    parse_f64(
                        record.get(
                            disk_size_col
                        )
                    ),

                disk_time:
                    parse_f64(
                        record.get(
                            disk_time_col
                        )
                    ),

                simulated_latency:
                    parse_f64(
                        record.get(
                            latency_col
                        )
                    ),

                from_flash_cache:
                    parse_f32(
                        record.get(
                            flash_col
                        )
                    ),

                cache_hit:
                    cache_hit_text
                        .parse::<f32>()
                        .unwrap_or(0.0),
            };


        events_by_file
            .entry(
                filename
            )
            .or_insert_with(
                Vec::new
            )
            .push(
                event
            );
    }


    println!(
        "Valid READ requests: {}",
        valid_reads
    );


    println!(
        "Files/blobs with READs: {}",
        events_by_file.len()
    );


    // ========================================================
    // SORT EACH FILE CHRONOLOGICALLY
    // ========================================================

    for events in
        events_by_file
            .values_mut()
    {
        events.sort_by(
            |a, b| {
                a.start_time
                    .partial_cmp(
                        &b.start_time
                    )
                    .unwrap_or(
                        Ordering::Equal
                    )
            }
        );
    }


    // ========================================================
    // CREATE SAMPLES
    // ========================================================

    let mut samples:
        Vec<Sample> =
        Vec::new();


    for (
        filename,
        events,
    ) in
        events_by_file.iter()
    {
        if events.len()
            <= HISTORY_LEN
        {
            continue;
        }


        for target_index in
            HISTORY_LEN
                ..events.len()
        {
            let mut features =
                vec![
                    0.0f32;
                    NUM_VARIABLES
                        * HISTORY_LEN
                ];


            for step in
                0..HISTORY_LEN
            {
                let event_index =
                    target_index
                        - HISTORY_LEN
                        + step;


                let event =
                    &events[
                        event_index
                    ];


                let previous =
                    if event_index > 0 {
                        Some(
                            &events[
                                event_index
                                    - 1
                            ]
                        )
                    } else {
                        None
                    };


                // =================================================
                // 0. INTER-ARRIVAL TIME
                // =================================================

                let inter_arrival =
                    match previous {
                        Some(prev) => {
                            (
                                event.start_time
                                    - prev.start_time
                            )
                                .max(0.0)
                        }

                        None => 0.0,
                    };


                features[
                    step
                ] =
                    inter_arrival
                        .ln_1p()
                        as f32;


                // =================================================
                // 1. REQUEST SIZE
                // =================================================

                features[
                    HISTORY_LEN
                        + step
                ] =
                    event
                        .request_io_size
                        .max(0.0)
                        .ln_1p()
                        as f32;


                // =================================================
                // 2. OFFSET DELTA
                // =================================================

                let offset_delta =
                    match previous {
                        Some(prev) => {
                            (
                                event.file_offset
                                    - prev.file_offset
                            )
                                .abs()
                        }

                        None => 0.0,
                    };


                features[
                    2 * HISTORY_LEN
                        + step
                ] =
                    offset_delta
                        .ln_1p()
                        as f32;


                // =================================================
                // 3. CACHE-HIT HISTORY
                // =================================================

                features[
                    3 * HISTORY_LEN
                        + step
                ] =
                    event.cache_hit;


                // =================================================
                // 4. DISK I/O SIZE
                // =================================================

                features[
                    4 * HISTORY_LEN
                        + step
                ] =
                    event
                        .disk_io_size
                        .max(0.0)
                        .ln_1p()
                        as f32;


                // =================================================
                // 5. DISK TIME
                // =================================================

                features[
                    5 * HISTORY_LEN
                        + step
                ] =
                    event
                        .disk_time
                        .max(0.0)
                        as f32;


                // =================================================
                // 6. SIMULATED LATENCY
                // =================================================

                features[
                    6 * HISTORY_LEN
                        + step
                ] =
                    event
                        .simulated_latency
                        .max(0.0)
                        as f32;


                // =================================================
                // 7. FLASH CACHE
                // =================================================

                features[
                    7 * HISTORY_LEN
                        + step
                ] =
                    event
                        .from_flash_cache;
            }


            let target_event =
                &events[
                    target_index
                ];


            let offset =
                target_event
                    .file_offset
                    .max(0.0)
                    as u64;


            let blob_id =
                format!(
                    "{}@{}",
                    filename,
                    offset
                );


            samples.push(
                Sample {
                    features,

                    target:
                        target_event
                            .cache_hit,

                    target_time:
                        target_event
                            .start_time,

                    blob_id,

                    request_size_bytes:
                        target_event
                            .request_io_size
                            .max(1.0)
                            as u64,
                }
            );
        }
    }


    // ========================================================
    // GLOBAL CHRONOLOGICAL ORDER
    // ========================================================

    samples.sort_by(
        |a, b| {
            a.target_time
                .partial_cmp(
                    &b.target_time
                )
                .unwrap_or(
                    Ordering::Equal
                )
        }
    );


    println!(
        "Generated samples: {}",
        samples.len()
    );


    // ========================================================
    // TRAIN / TEST SPLIT
    // ========================================================

    let split_index =
        (
            samples.len()
                as f32
                * TRAIN_RATIO
        )
            as usize;


    let train_samples =
        &samples[
            ..split_index
        ];


    let test_samples =
        &samples[
            split_index..
        ];


    println!(
        "Training samples: {}",
        train_samples.len()
    );


    println!(
        "Test samples: {}",
        test_samples.len()
    );


    let train_hits =
        train_samples
            .iter()
            .filter(
                |x|
                    x.target == 1.0
            )
            .count();


    let test_hits =
        test_samples
            .iter()
            .filter(
                |x|
                    x.target == 1.0
            )
            .count();


    println!(
        "Training hits: {}",
        train_hits
    );


    println!(
        "Training misses: {}",
        train_samples.len()
            - train_hits
    );


    println!(
        "Test hits: {}",
        test_hits
    );


    println!(
        "Test misses: {}",
        test_samples.len()
            - test_hits
    );


    // ========================================================
    // NORMALIZATION
    // ========================================================

    let (
        feature_means,
        feature_stds,
    ) =
        calculate_feature_stats(
            train_samples
        );


    let train_flat =
        normalized_flat_data(
            train_samples,
            &feature_means,
            &feature_stds,
        );


    let test_flat =
        normalized_flat_data(
            test_samples,
            &feature_means,
            &feature_stds,
        );


    let train_targets:
        Vec<f32> =
        train_samples
            .iter()
            .map(
                |x| x.target
            )
            .collect();


    let test_targets:
        Vec<f32> =
        test_samples
            .iter()
            .map(
                |x| x.target
            )
            .collect();


    // ========================================================
    // TENSORS
    // ========================================================

    let train_x =
        Tensor::from_vec(
            train_flat,
            (
                train_samples.len(),
                NUM_VARIABLES,
                HISTORY_LEN,
            ),
            &device,
        )?;


    let train_y =
        Tensor::from_vec(
            train_targets,
            (
                train_samples.len(),
                1,
            ),
            &device,
        )?;


    let test_x =
        Tensor::from_vec(
            test_flat,
            (
                test_samples.len(),
                NUM_VARIABLES,
                HISTORY_LEN,
            ),
            &device,
        )?;


    let test_y =
        Tensor::from_vec(
            test_targets,
            (
                test_samples.len(),
                1,
            ),
            &device,
        )?;


    println!();


    println!(
        "Train input: {:?}",
        train_x.dims()
    );


    println!(
        "Test input: {:?}",
        test_x.dims()
    );


    // ========================================================
    // MODEL
    // ========================================================

    let varmap =
        VarMap::new();


    let vb =
        VarBuilder::from_varmap(
            &varmap,
            DType::F32,
            &device,
        );


    let model =
        InvertedTransformer::new(
            vb
        )?;


    let mut optimizer =
        AdamW::new_lr(
            varmap.all_vars(),
            LEARNING_RATE,
        )?;


    // ========================================================
    // TRAINING
    // ========================================================

    let num_train =
        train_samples.len();


    let num_batches =
        (
            num_train
                + BATCH_SIZE
                - 1
        )
            / BATCH_SIZE;


    println!();


    println!(
        "Starting inverted Transformer training..."
    );


    println!(
        "Batch size: {}",
        BATCH_SIZE
    );


    println!(
        "Epochs: {}",
        EPOCHS
    );


    println!();


    for epoch in
        1..=EPOCHS
    {
        let mut total_loss =
            0.0f32;


        for batch_index in
            0..num_batches
        {
            let start =
                batch_index
                    * BATCH_SIZE;


            let batch_len =
                std::cmp::min(
                    BATCH_SIZE,
                    num_train
                        - start,
                );


            let batch_x =
                train_x
                    .narrow(
                        0,
                        start,
                        batch_len,
                    )?
                    .contiguous()?;


            let batch_y =
                train_y
                    .narrow(
                        0,
                        start,
                        batch_len,
                    )?
                    .contiguous()?;


            let logits =
                model.forward(
                    &batch_x
                )?;


            let loss =
                candle_nn::loss::
                    binary_cross_entropy_with_logit(
                        &logits,
                        &batch_y,
                    )?;


            let loss_value =
                loss
                    .to_scalar::<f32>()?;


            total_loss +=
                loss_value
                    * batch_len
                        as f32;


            optimizer
                .backward_step(
                    &loss
                )?;
        }


        println!(
            "Epoch {:2}/{:2} | BCE loss: {:.6}",
            epoch,
            EPOCHS,
            total_loss
                / num_train
                    as f32
        );
    }


    // ========================================================
    // TEST MODEL ONCE
    // ========================================================

    let num_test =
        test_samples.len();


    let test_batches =
        (
            num_test
                + BATCH_SIZE
                - 1
        )
            / BATCH_SIZE;


    let mut test_scores =
        vec![
            0.0f32;
            num_test
        ];


    let mut correct =
        0usize;

    let mut tp =
        0usize;

    let mut tn =
        0usize;

    let mut fp =
        0usize;

    let mut fn_count =
        0usize;


    for batch_index in
        0..test_batches
    {
        let start =
            batch_index
                * BATCH_SIZE;


        let batch_len =
            std::cmp::min(
                BATCH_SIZE,
                num_test
                    - start,
            );


        let batch_x =
            test_x
                .narrow(
                    0,
                    start,
                    batch_len,
                )?
                .contiguous()?;


        let batch_y =
            test_y
                .narrow(
                    0,
                    start,
                    batch_len,
                )?
                .contiguous()?;


        let logits =
            model.forward(
                &batch_x
            )?;


        let probabilities =
            ops::sigmoid(
                &logits
            )?;


        let scores =
            probabilities
                .to_vec2::<f32>()?;


        let targets =
            batch_y
                .to_vec2::<f32>()?;


        for i in
            0..batch_len
        {
            let score =
                scores[i][0];


            test_scores[
                start + i
            ] =
                score;


            let actual =
                if targets[i][0]
                    >= 0.5
                {
                    1u32
                } else {
                    0u32
                };


            let predicted =
                if score >= 0.5 {
                    1u32
                } else {
                    0u32
                };


            if actual == predicted {
                correct += 1;
            }


            match (
                predicted,
                actual,
            ) {
                (1, 1) =>
                    tp += 1,

                (0, 0) =>
                    tn += 1,

                (1, 0) =>
                    fp += 1,

                (0, 1) =>
                    fn_count += 1,

                _ => {}
            }
        }
    }


    // ========================================================
    // CLASSIFICATION METRICS
    // ========================================================

    let accuracy =
        correct as f64
            / num_test as f64;


    let precision =
        tp as f64
            /
            (
                tp + fp
            )
                .max(1)
                as f64;


    let recall =
        tp as f64
            /
            (
                tp + fn_count
            )
                .max(1)
                as f64;


    let f1 =
        if precision + recall
            > 0.0
        {
            2.0
                * precision
                * recall
                /
                (
                    precision
                        + recall
                )
        } else {
            0.0
        };


    println!();

    println!(
        "================================"
    );

    println!(
        "ITRANSFORMER TEST RESULTS"
    );

    println!(
        "================================"
    );


    println!(
        "Accuracy: {:.2}%",
        accuracy * 100.0
    );


    println!(
        "Precision: {:.4}",
        precision
    );


    println!(
        "Recall: {:.4}",
        recall
    );


    println!(
        "F1: {:.4}",
        f1
    );


    println!(
        "TP={} TN={} FP={} FN={}",
        tp,
        tn,
        fp,
        fn_count
    );


    // ========================================================
    // LRU BASELINE
    // ========================================================

    let mut lru =
        LruPlacementEngine::new(
            DRAM_CAPACITY,
            SSD_CAPACITY,
            NVME_CAPACITY,
        );


    for sample in
        test_samples
    {
        lru.process_access(
            &sample.blob_id,
            sample
                .request_size_bytes,
        );
    }


    // ========================================================
    // THRESHOLD SWEEP
    // ========================================================

    println!();

    println!(
        "=============================================================="
    );

    println!(
        "ITRANSFORMER SCORE-THRESHOLD SWEEP"
    );

    println!(
        "=============================================================="
    );


    println!(
        "Cache capacities:"
    );


    println!(
        "DRAM = {} KB | SSD = {} MB | NVMe = {} MB",
        DRAM_CAPACITY / KIB,
        SSD_CAPACITY / MIB,
        NVME_CAPACITY / MIB
    );


    println!();


    let mut sweep_results:
        Vec<SweepResult> =
        Vec::new();


    for (
        dram_threshold,
        ssd_threshold,
    ) in THRESHOLD_PAIRS
    {
        let result =
            run_score_policy(
                test_samples,
                &test_scores,
                dram_threshold,
                ssd_threshold,
            );


        sweep_results.push(
            result
        );
    }


    println!(
        "{:<8} {:<8} {:>10} {:>10} {:>12} {:>10} {:>12} {:>10}",
        "DRAM-T",
        "SSD-T",
        "Hit %",
        "Miss %",
        "ByteMiss %",
        "Evict",
        "Moved MB",
        "Demote"
    );


    println!(
        "--------------------------------------------------------------------------------"
    );


    for result in
        &sweep_results
    {
        println!(
            "{:<8.2} {:<8.2} {:>9.2}% {:>9.2}% {:>11.2}% {:>10} {:>12.2} {:>10}",
            result.dram_threshold,
            result.ssd_threshold,

            result.stats.hit_ratio()
                * 100.0,

            result.stats.miss_ratio()
                * 100.0,

            result.stats.byte_miss_ratio()
                * 100.0,

            result.stats.evictions,

            result.stats.bytes_moved
                as f64
                / MIB as f64,

            result.stats.demotions,
        );
    }


    println!();


    println!(
        "LRU baseline:"
    );


    println!(
        "Hit = {:.2}% | Miss = {:.2}% | Byte miss = {:.2}% | Evictions = {} | Moved = {:.2} MB",
        lru.stats.hit_ratio()
            * 100.0,

        lru.stats.miss_ratio()
            * 100.0,

        lru.stats.byte_miss_ratio()
            * 100.0,

        lru.stats.evictions,

        lru.stats.bytes_moved
            as f64
            / MIB as f64
    );


    // ========================================================
    // SELECT BEST PRACTICAL THRESHOLD
    // ========================================================

    let allowed_miss_ratio =
        lru.stats.miss_ratio()
            + 0.002;


    let mut best_index:
        Option<usize> =
        None;


    for (
        index,
        result,
    ) in
        sweep_results
            .iter()
            .enumerate()
    {
        if result.stats
            .miss_ratio()
            <= allowed_miss_ratio
        {
            match best_index {
                None => {
                    best_index =
                        Some(index);
                }

                Some(current) => {
                    let current_result =
                        &sweep_results[
                            current
                        ];


                    if result
                        .stats
                        .bytes_moved
                        <
                        current_result
                            .stats
                            .bytes_moved
                    {
                        best_index =
                            Some(index);
                    }
                }
            }
        }
    }


    if best_index.is_none() {
        best_index =
            sweep_results
                .iter()
                .enumerate()
                .min_by(
                    |(_, a), (_, b)| {
                        a.stats
                            .miss_ratio()
                            .partial_cmp(
                                &b.stats
                                    .miss_ratio()
                            )
                            .unwrap_or(
                                Ordering::Equal
                            )
                    }
                )
                .map(
                    |(index, _)|
                        index
                );
    }


    // ========================================================
    // BEST THRESHOLD RESULT
    // ========================================================

    if let Some(index) =
        best_index
    {
        let best =
            &sweep_results[
                index
            ];


        println!();

        println!(
            "=============================================================="
        );

        println!(
            "BEST PRACTICAL THRESHOLD CONFIGURATION"
        );

        println!(
            "=============================================================="
        );


        println!(
            "DRAM threshold: {:.2}",
            best.dram_threshold
        );


        println!(
            "SSD threshold: {:.2}",
            best.ssd_threshold
        );


        println!();


        println!(
            "iTransformer hit ratio: {:.2}%",
            best.stats.hit_ratio()
                * 100.0
        );


        println!(
            "LRU hit ratio:          {:.2}%",
            lru.stats.hit_ratio()
                * 100.0
        );


        println!();


        println!(
            "iTransformer miss ratio: {:.2}%",
            best.stats.miss_ratio()
                * 100.0
        );


        println!(
            "LRU miss ratio:          {:.2}%",
            lru.stats.miss_ratio()
                * 100.0
        );


        println!();


        println!(
            "iTransformer byte miss: {:.2}%",
            best.stats.byte_miss_ratio()
                * 100.0
        );


        println!(
            "LRU byte miss:          {:.2}%",
            lru.stats.byte_miss_ratio()
                * 100.0
        );


        println!();


        println!(
            "iTransformer evictions: {}",
            best.stats.evictions
        );


        println!(
            "LRU evictions:          {}",
            lru.stats.evictions
        );


        println!();


        println!(
            "iTransformer data moved: {:.2} MB",
            best.stats.bytes_moved
                as f64
                / MIB as f64
        );


        println!(
            "LRU data moved:          {:.2} MB",
            lru.stats.bytes_moved
                as f64
                / MIB as f64
        );


        let movement_reduction =
            if lru.stats
                .bytes_moved
                > 0
            {
                (
                    1.0
                        -
                        best.stats
                            .bytes_moved
                            as f64
                            /
                            lru.stats
                                .bytes_moved
                                as f64
                )
                    * 100.0
            } else {
                0.0
            };


        let eviction_reduction =
            if lru.stats
                .evictions
                > 0
            {
                (
                    1.0
                        -
                        best.stats
                            .evictions
                            as f64
                            /
                            lru.stats
                                .evictions
                                as f64
                )
                    * 100.0
            } else {
                0.0
            };


        println!();


        println!(
            "Data-movement reduction vs LRU: {:.2}%",
            movement_reduction
        );


        println!(
            "Eviction reduction vs LRU: {:.2}%",
            eviction_reduction
        );


        println!();


        println!(
            "Final tier usage:"
        );


        println!(
            "DRAM: {} / {} bytes",
            best.dram_used,
            DRAM_CAPACITY
        );


        println!(
            "SSD: {} / {} bytes",
            best.ssd_used,
            SSD_CAPACITY
        );


        println!(
            "NVMe: {} / {} bytes",
            best.nvme_used,
            NVME_CAPACITY
        );


        println!(
            "Blocks managed: {}",
            best.blocks_managed
        );
    }


    // ========================================================
    // THROUGHPUT BENCHMARK
    // ========================================================

    run_throughput_benchmark(
        &model,
        &test_x,
        num_test,
    )?;


    Ok(())
}