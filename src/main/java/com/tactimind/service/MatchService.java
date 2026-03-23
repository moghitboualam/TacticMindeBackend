package com.tactimind.service;

import com.tactimind.dto.MatchDTO;
import com.tactimind.model.Match;
import com.tactimind.repository.MatchRepository;
import lombok.RequiredArgsConstructor;
import org.springframework.stereotype.Service;

import java.util.List;
import java.util.stream.Collectors;

@Service
@RequiredArgsConstructor
public class MatchService {

    private final MatchRepository matchRepository;

    public List<MatchDTO> getAllMatches() {
        return matchRepository.findAll().stream()
                .map(this::mapToDTO)
                .collect(Collectors.toList());
    }

    public MatchDTO getMatchById(Long id) {
        Match match = matchRepository.findById(id)
                .orElseThrow(() -> new RuntimeException("Match not found"));
        return mapToDTO(match);
    }
    
    // A simplified mapper. In a real project, we would use MapStruct or similar.
    private MatchDTO mapToDTO(Match match) {
        var builder = MatchDTO.builder()
                .id(match.getId())
                .homeTeam(match.getHomeTeam())
                .awayTeam(match.getAwayTeam())
                .date(match.getDate())
                .status(match.getStatus())
                .score(match.getScore());

        if (match.getMatchStat() != null) {
            builder.possession(match.getMatchStat().getPossession())
                    .xG(match.getMatchStat().getXG())
                    .passes(match.getMatchStat().getPasses())
                    .possessionStr(match.getMatchStat().getPossessionStr())
                    .xGStr(match.getMatchStat().getXGStr())
                    .passesStr(match.getMatchStat().getPassesStr())
                    .pressingTimeStr(match.getMatchStat().getPressingTimeStr());
        }

        if (match.getEvents() != null) {
            builder.events(match.getEvents().stream().map(e -> 
                MatchDTO.MatchEventDTO.builder()
                        .id(e.getId())
                        .minute(e.getMinute())
                        .type(e.getType())
                        .label(e.getLabel())
                        .team(e.getTeam())
                        .build()
            ).collect(Collectors.toList()));
        }

        return builder.build();
    }
}
