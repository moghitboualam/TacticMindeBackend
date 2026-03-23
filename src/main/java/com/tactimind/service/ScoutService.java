package com.tactimind.service;

import com.tactimind.dto.ScoutPlayerDTO;
import com.tactimind.model.ScoutPlayer;
import com.tactimind.repository.ScoutPlayerRepository;
import lombok.RequiredArgsConstructor;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.Pageable;
import org.springframework.data.jpa.domain.Specification;
import org.springframework.stereotype.Service;

import java.util.List;
import java.util.stream.Collectors;

@Service
@RequiredArgsConstructor
public class ScoutService {

    private final ScoutPlayerRepository scoutPlayerRepository;

    public Page<ScoutPlayerDTO> searchPlayers(
            String position, Integer minRating, Integer maxAge, Boolean trending, Pageable pageable) {

        Specification<ScoutPlayer> spec = Specification.where(null);

        if (position != null && !position.isEmpty()) {
            spec = spec.and((root, query, cb) -> cb.equal(root.get("position"), position));
        }

        if (minRating != null) {
            spec = spec.and((root, query, cb) -> cb.greaterThanOrEqualTo(root.get("rating"), minRating));
        }

        if (maxAge != null) {
            spec = spec.and((root, query, cb) -> cb.lessThanOrEqualTo(root.get("age"), maxAge));
        }

        if (trending != null && trending) {
            spec = spec.and((root, query, cb) -> cb.isTrue(root.get("trending")));
        }

        return scoutPlayerRepository.findAll(spec, pageable).map(this::mapToDTO);
    }

    public ScoutPlayerDTO getPlayerById(Long id) {
        return scoutPlayerRepository.findById(id)
                .map(this::mapToDTO)
                .orElseThrow(() -> new RuntimeException("Scout Player not found"));
    }

    public List<ScoutPlayerDTO> comparePlayers(List<Long> ids) {
        return scoutPlayerRepository.findAllById(ids).stream()
                .map(this::mapToDTO)
                .collect(Collectors.toList());
    }

    private ScoutPlayerDTO mapToDTO(ScoutPlayer player) {
        return ScoutPlayerDTO.builder()
                .id(player.getId())
                .name(player.getName())
                .age(player.getAge())
                .club(player.getClub())
                .position(player.getPosition())
                .nationality(player.getNationality())
                .rating(player.getRating())
                .adaptability(player.getAdaptability())
                .speed(player.getSpeed())
                .endurance(player.getEndurance())
                .marketValue(player.getMarketValue())
                .trending(player.getTrending())
                .build();
    }
}
