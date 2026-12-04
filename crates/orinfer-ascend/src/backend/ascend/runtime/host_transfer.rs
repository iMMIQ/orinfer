//! Bounded host-cache transfers. Pageable cache bytes never back an active DMA.
use super::*;

type DownloadRegion = (Buffer, usize, usize, usize);
type DownloadTask<'a> = (&'a [DownloadRegion], &'a mut [u8]);

impl Session {
    /// Call after synchronizing producers. Regions may leave holes in the host bank.
    /// Each completed slab is copied before reuse; failed DMA retains native backing.
    pub(crate) fn download_regions(
        &self,
        regions: &[DownloadRegion],
        output: &mut [u8],
    ) -> Result<()> {
        self.download_bank_regions(&mut [(regions, output)])
    }
    /// Pipeline D2H downloads across multiple host banks in one double-buffered
    /// pass. Regions may leave holes; failed validation starts no DMA.
    pub(crate) fn download_bank_regions(&self, tasks: &mut [DownloadTask<'_>]) -> Result<()> {
        for (regions, output) in tasks.iter() {
            for (buffer, source, destination, bytes) in *regions {
                self.require(buffer)?;
                buffer.range(*source, *bytes)?;
                MemoryRange {
                    offset: *destination,
                    bytes: *bytes,
                }
                .within(output.len())?;
            }
        }
        let target_slab = if self.context.limits.pinned_bytes >= (16 << 20) {
            8 << 20
        } else {
            4 << 20
        };
        let capacity = target_slab.min(self.context.limits.pinned_bytes);
        let double_buffer = capacity.saturating_mul(2) <= self.context.limits.pinned_bytes;
        self.pinned_cache
            .borrow_mut()
            .retain(|h| h.bytes <= capacity || Rc::strong_count(h) != 1);
        type Piece = (Buffer, usize, usize, usize, usize, usize);
        type Slab = (Ticket, Rc<Pinned>, Vec<Piece>);
        let mut bank_index = 0;
        let mut region_index = 0;
        let mut offset = 0;
        let next_slab = |tasks: &[DownloadTask<'_>],
                         bank_index: &mut usize,
                         region_index: &mut usize,
                         offset: &mut usize|
         -> Result<Option<Slab>> {
            while *bank_index < tasks.len() {
                if *region_index >= tasks[*bank_index].0.len() {
                    *bank_index += 1;
                    *region_index = 0;
                    *offset = 0;
                    continue;
                }
                let host = self.input_pinned(capacity)?;
                let mut pieces = vec![];
                let mut written = 0;
                while *bank_index < tasks.len() && written < capacity {
                    let regions = tasks[*bank_index].0;
                    if *region_index >= regions.len() {
                        *bank_index += 1;
                        *region_index = 0;
                        *offset = 0;
                        continue;
                    }
                    let (buffer, source, destination, bytes) = &regions[*region_index];
                    let count = (bytes - *offset).min(capacity - written);
                    if count > 0 {
                        pieces.push((
                            buffer.clone(),
                            source + *offset,
                            *bank_index,
                            destination + *offset,
                            written,
                            count,
                        ));
                    }
                    written += count;
                    *offset += count;
                    if *offset == *bytes {
                        *region_index += 1;
                        *offset = 0;
                    }
                }
                if pieces.is_empty() {
                    continue;
                }
                let ticket = self.submit(
                    self.context.transfer,
                    Retained {
                        _buffers: pieces.iter().map(|(b, ..)| b.clone()).collect(),
                        _host: Some(Rc::clone(&host)),
                        _extra: None,
                    },
                    |stream| {
                        for (buffer, source, _, _, start, count) in &pieces {
                            let pointer = buffer.range(*source, *count)?;
                            check(
                                // SAFETY: Validated extents; completion retains both DMA buffers. D2H=2.
                                unsafe {
                                    (self.context.api.memcpy)(
                                        host.pointer.cast::<u8>().add(*start).cast(),
                                        *count,
                                        pointer,
                                        *count,
                                        2,
                                        stream,
                                    )
                                },
                                "ACL host-cache download",
                            )?;
                        }
                        Ok(())
                    },
                )?;
                return Ok(Some((ticket, host, pieces)));
            }
            Ok(None)
        };
        let finish_slab =
            |(ticket, host, pieces): Slab, tasks: &mut [DownloadTask<'_>]| -> Result<()> {
                ticket.wait()?;
                for (_, _, bidx, destination, start, count) in pieces {
                    let output = &mut tasks[bidx].1;
                    // SAFETY: DMA completed; both host ranges span count bytes.
                    unsafe {
                        ptr::copy_nonoverlapping(
                            host.pointer.cast::<u8>().add(start),
                            output.as_mut_ptr().add(destination),
                            count,
                        );
                    }
                }
                Ok(())
            };
        let mut inflight = next_slab(tasks, &mut bank_index, &mut region_index, &mut offset)?;
        while let Some(current) = inflight.take() {
            if double_buffer {
                let queued = next_slab(tasks, &mut bank_index, &mut region_index, &mut offset)?;
                finish_slab(current, tasks)?;
                inflight = queued;
            } else {
                finish_slab(current, tasks)?;
                inflight = next_slab(tasks, &mut bank_index, &mut region_index, &mut offset)?;
            }
        }
        self.reap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::ascend::tests::Fixture;
    #[test]
    fn scattered_host_cache_transfers_split_and_validate_before_dma() {
        let mut fixture = Fixture::new();
        let session = fixture.session_with_limits(Limits {
            device_bytes: 128,
            pinned_bytes: 8,
            timeout_ms: 100,
        });
        let a = session.allocate(29).unwrap();
        let b = session.allocate(29).unwrap();
        let expected = (0..29).collect::<Vec<u8>>();
        session.fill(&a, 99).unwrap();
        session
            .upload_regions(&[
                (a.clone(), 3, &expected[..17]),
                (a.clone(), 22, &expected[17..24]),
            ])
            .unwrap()
            .wait()
            .unwrap();
        session.synchronize().unwrap();
        let mut host = vec![0; 35];
        session
            .download_regions(&[(a.clone(), 3, 2, 17), (a.clone(), 22, 25, 7)], &mut host)
            .unwrap();
        assert_eq!(&host[2..19], &expected[..17]);
        assert_eq!(&host[25..32], &expected[17..24]);
        assert_eq!(&host[19..25], &[0; 6]);
        assert!(session.pinned_bytes() <= 8);
        session.fill(&b, 0).unwrap();
        session
            .upload_regions(&[(b.clone(), 3, &host[2..19]), (b.clone(), 22, &host[25..32])])
            .unwrap()
            .wait()
            .unwrap();
        session.synchronize().unwrap();
        let mut actual = vec![0; 35];
        session
            .download_regions(
                &[(b.clone(), 3, 2, 17), (b.clone(), 22, 25, 7)],
                &mut actual,
            )
            .unwrap();
        assert_eq!(host, actual);
        assert!(
            session
                .download_regions(&[(a.clone(), 0, 0, 4), (a.clone(), 28, 10, 2)], &mut host)
                .is_err()
        );
        assert_eq!(host, actual, "bad tail must not start an earlier valid DMA");
        let mut bank0 = vec![0u8; 20];
        let mut bank1 = vec![0u8; 20];
        let r0 = [(a.clone(), 3, 1, 10), (a.clone(), 13, 12, 5)];
        let r1 = [(b.clone(), 22, 4, 7)];
        session
            .download_bank_regions(&mut [(&r0, &mut bank0), (&r1, &mut bank1)])
            .unwrap();
        assert_eq!(&bank0[1..11], &expected[..10]);
        assert_eq!(&bank0[12..17], &expected[10..15]);
        assert_eq!(&bank1[4..11], &expected[17..24]);
        drop((r0, r1, a, b, session));
        fixture.assert_clean();
    }
}
